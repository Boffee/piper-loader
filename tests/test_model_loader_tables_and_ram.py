"""Contract tests for `ModelLoader` `offload_tables` integration and `HostStore` RAM/cooling policies."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    GpuRuntime,
    HostStore,
    ModelLoader,
    SafetensorsIndex,
    TableStats,
    lookup_rows,
    stream_blocks,
    stream_rows,
    use_block,
)
from tests._helpers import save_file
from tests._model_loader_fixtures import HybridPleModel as _HybridPleModel


def _assert_offload_table_validation(opened: dict[str, object], host: HostStore) -> None:
    with torch.device("meta"):
        s_bad = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    with pytest.raises(ValueError, match="contained in offload_tables"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_blocks=(s_bad.layers[0].ple,),
            offload_tables=(s_bad.layers[0],),
        )
    with pytest.raises(ValueError, match="exactly 1 bound weight"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0],),
        )
    mem_w = dict(opened.items())
    mem_w["layers.0.ple.weight"] = torch.randn(16, 64)
    with pytest.raises(ValueError, match="disk-backed"):
        ModelLoader(
            s_bad,
            mem_w,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0].ple,),
        )
    s_bad.layers[1].ple.weight = s_bad.layers[0].ple.weight
    with pytest.raises(ValueError, match="cannot cross an offload boundary"):
        ModelLoader(
            s_bad,
            opened,  # type: ignore[arg-type]
            store=host,
            device="cpu",
            offload_tables=(s_bad.layers[0].ple,),
        )


def test_model_loader_offload_tables_auto_exclusion_lifecycle_and_validation(tmp_path: Path) -> None:
    """`offload_tables` auto-excludes tables from `offload_blocks`, stays always-offloaded, and cleans up."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader import open_checkpoint, unfold_quantized_checkpoint

    torch.manual_seed(204)
    ref = _HybridPleModel(n_layers=3, dim=64, vocab=16)
    q_ple = ConvRotInt8Tensor.from_hp(ref.layers[1].ple.weight.detach().to(torch.bfloat16), group_size=64)
    raw_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    raw_weights["layers.1.ple.weight"] = q_ple
    flat, meta = unfold_quantized_checkpoint(raw_weights)
    save_file(flat, tmp_path / "ple_model.safetensors", metadata=meta)
    opened = open_checkpoint(tmp_path / "ple_model.safetensors")

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _HybridPleModel(n_layers=3, dim=64, vocab=16)
    loader = ModelLoader(
        shell,
        opened,
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )

    proj_bytes = ref.layers[0].proj.weight.nbytes
    assert (loader.min_vram_bytes, loader.full_vram_bytes) == (
        ref.stem.weight.nbytes + proj_bytes,
        ref.stem.weight.nbytes + 3 * proj_bytes,
    )
    assert all(f"layers.{i}.ple.weight" in loader.parameter_names for i in range(3))

    loader.load(max_vram_bytes=loader.min_vram_bytes)
    tstats = loader.table_stats
    assert isinstance(tstats, TableStats) and tstats.num_tables == 3
    ids = torch.tensor([0, 5, 11], dtype=torch.int64)
    ples = [layer.ple for layer in shell.layers]
    refs = [ref.layers[0].ple.weight[ids], q_ple.dequantize()[ids], ref.layers[2].ple.weight[ids]]
    for layer, ple, expected in zip(shell.layers, stream_rows(ples, loader, ids), refs, strict=True):
        assert layer.ple.weight.device.type == "meta"
        torch.testing.assert_close(ple, expected)

    loader.load(max_vram_bytes=None)
    assert loader.num_resident_blocks == 3 and loader.num_streamed_blocks == 0
    assert loader.is_offloaded and loader.table_stats is not None
    assert loader.table_stats.num_tables == 3
    for layer, ple, expected in zip(shell.layers, stream_rows(ples, loader, ids), refs, strict=True):
        assert layer.ple.weight.device.type == "meta"
        torch.testing.assert_close(ple, expected)

    x = torch.randn(2, 64)
    h, h_ref = shell.stem(x), ref.stem(x)
    for layer, ref_layer in zip(stream_blocks(shell.layers, loader), ref.layers, strict=True):
        h, h_ref = layer.proj(h), ref_layer.proj(h_ref)
    torch.testing.assert_close(h, h_ref)

    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([Adapter({"layers.0.ple.weight": torch.zeros(16, 64)})], [1.0])
    loader.set_adapters(
        [Adapter({"layers.0.ple.weight": torch.zeros(16, 64)}, allow_partial_targets=True)], [1.0]
    )
    with pytest.raises(ValueError, match="does not belong"):
        lookup_rows(nn.Embedding(4, 4), loader, ids[:1])

    loader.unload()
    assert shell.layers[0].ple.weight.device.type == "meta" and not loader.is_offloaded
    assert loader.table_stats is not None and loader.table_stats.num_tables == 3
    loader.close()
    with pytest.raises(RuntimeError, match="closed"):
        lookup_rows(shell.layers[0].ple, loader, ids)
    _assert_offload_table_validation(dict(opened.items()), host)


class _TwoTableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(64, 64, bias=False)
        self.big_tbl = nn.Embedding(256, 64, dtype=torch.bfloat16)  # 32,768 B dense
        self.small_tbl = nn.Embedding(64, 64, dtype=torch.bfloat16)  # 8,192 B dense (4:1 ratio)


def test_model_loader_table_cache_bytes_validation_caching_and_meta(tmp_path: Path) -> None:
    """`max_table_cache_bytes` validates strictly, caches rows, clears on unload, and skips meta RAM."""
    torch.manual_seed(209)
    ref = _TwoTableModel()
    ckpt = tmp_path / "two_tables.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        s_bad = _TwoTableModel()
    with pytest.raises(ValueError, match="max_table_cache_bytes"):
        ModelLoader(
            s_bad, idx, store=host, device="cpu",
            offload_tables=(s_bad.big_tbl,), max_table_cache_bytes=-1,
        )
    with pytest.raises(TypeError, match="max_table_cache_bytes"):
        ModelLoader(
            s_bad, idx, store=host, device="cpu",
            offload_tables=(s_bad.big_tbl,), max_table_cache_bytes=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="max_table_cache_bytes requires offload_tables"):
        ModelLoader(s_bad, idx, store=host, device="cpu", max_table_cache_bytes=4096)

    # Single table: cache hits avoid repeated disk reads; unload() clears cached rows while preserving capacity.
    with torch.device("meta"):
        s_one = _TwoTableModel()
    with ModelLoader(
        s_one, idx, store=host, device="cpu", offload_tables=(s_one.big_tbl,), max_table_cache_bytes=8192
    ) as ldr_one:
        ldr_one.load(max_vram_bytes=ldr_one.min_vram_bytes)
        st = ldr_one.table_stats
        assert st is not None
        cap = st.max_cached_rows
        assert 0 < cap < 256
        q = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q), ref.big_tbl.weight[q])
        assert ldr_one.table_stats is not None and ldr_one.table_stats.disk_reads == 4
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q), ref.big_tbl.weight[q])
        st2 = ldr_one.table_stats
        assert st2 is not None and st2.disk_reads == 4 and st2.cache_hits == 4
        ldr_one.unload()
        st3 = ldr_one.table_stats
        assert st3 is not None and st3.num_cached_rows == 0 and st3.max_cached_rows == cap
        ldr_one.load(max_vram_bytes=ldr_one.min_vram_bytes)
        assert torch.equal(lookup_rows(s_one.big_tbl, ldr_one, q[:2]), ref.big_tbl.weight[q[:2]])
        st4 = ldr_one.table_stats
        assert st4 is not None and st4.disk_reads == 6 and st4.num_cached_rows == 2
        ldr_one.close()

    # Meta device validates max_table_cache_bytes without eagerly allocating RAM or pinned staging.
    with torch.device("meta"):
        s_meta = _TwoTableModel()
    regs_before = rt._get_fake_stats()["registered_regions"]
    with ModelLoader(
        s_meta, idx, store=host, device="meta",
        offload_tables=(s_meta.big_tbl,), max_table_cache_bytes=512 << 20,
    ) as ldr_meta:
        assert ldr_meta.table_stats is not None and ldr_meta.table_stats.max_cached_rows == 0
        assert rt._get_fake_stats()["registered_regions"] == regs_before
        ldr_meta.close()


def test_model_loader_table_cache_bytes_unified_and_proportional_split(tmp_path: Path) -> None:
    """Same-`row_bytes` tables share one unified cache; distinct `row_bytes` groups split proportionally."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader import open_checkpoint, unfold_quantized_checkpoint

    torch.manual_seed(210)
    ref = _TwoTableModel()
    ckpt = tmp_path / "two_tables_split.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=4 << 20, max_pageable_bytes=0)

    total_budget = 10_000
    with torch.device("meta"):
        s_two = _TwoTableModel()
    with ModelLoader(
        s_two, idx, store=host, device="cpu",
        offload_tables=(s_two.big_tbl, s_two.small_tbl),
        max_table_cache_bytes=total_budget,
    ) as ldr_two:
        ldr_two.load(max_vram_bytes=ldr_two.min_vram_bytes)
        st_two = ldr_two.table_stats
        assert st_two is not None and st_two.num_open_files == 1
        assert 0 < st_two.max_cached_rows * 128 < total_budget
        q = torch.tensor([0, 5, 11], dtype=torch.int64)
        outs = [t.clone() for t in stream_rows((s_two.big_tbl, s_two.small_tbl), ldr_two, q)]
        assert torch.equal(outs[0], ref.big_tbl.weight[q])
        assert torch.equal(outs[1], ref.small_tbl.weight[q])
        # Repeat hits the shared unified cache for both tables.
        outs2 = [t.clone() for t in stream_rows((s_two.big_tbl, s_two.small_tbl), ldr_two, q)]
        assert torch.equal(outs2[0], ref.big_tbl.weight[q])
        assert torch.equal(outs2[1], ref.small_tbl.weight[q])
        assert ldr_two.table_stats is not None and ldr_two.table_stats.cache_hits == 6
        ldr_two.close()

    q_big = ConvRotInt8Tensor.from_hp(ref.big_tbl.weight.detach(), group_size=64)
    q_weights: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    q_weights["big_tbl.weight"] = q_big
    flat, meta = unfold_quantized_checkpoint(q_weights)
    q_ckpt = tmp_path / "two_tables_quant.safetensors"
    save_file(flat, q_ckpt, metadata=meta)
    q_opened = open_checkpoint(q_ckpt)
    with torch.device("meta"):
        s_q = _TwoTableModel()
    with ModelLoader(
        s_q, q_opened, store=host, device="cpu",
        offload_tables=(s_q.big_tbl, s_q.small_tbl),
        max_table_cache_bytes=8192,
    ) as ldr_q:
        ldr_q.load(max_vram_bytes=ldr_q.min_vram_bytes)
        assert ldr_q.table_stats is not None and ldr_q.table_stats.max_cached_rows > 0
        q_ids = torch.tensor([1, 4], dtype=torch.int64)
        torch.testing.assert_close(lookup_rows(s_q.big_tbl, ldr_q, q_ids), q_big.dequantize()[q_ids])
        reads_q = ldr_q.table_stats.disk_reads
        torch.testing.assert_close(lookup_rows(s_q.big_tbl, ldr_q, q_ids), q_big.dequantize()[q_ids])
        st_q = ldr_q.table_stats
        assert st_q is not None and st_q.disk_reads == reads_q and st_q.cache_hits == 2
        ldr_q.close()


def test_model_loader_offload_tables_allows_zero_strength_adapter_targets(tmp_path: Path) -> None:
    """Zero effective strength on an `offload_tables` target must not raise in `set_adapters` or `load`."""
    torch.manual_seed(215)
    ref = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    ckpt = tmp_path / "ple_zero_strength.safetensors"
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, ckpt)
    idx = SafetensorsIndex.open(ckpt)
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _HybridPleModel(n_layers=2, dim=64, vocab=16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_blocks=(shell.layers,),
        offload_tables=[layer.ple for layer in shell.layers],
        num_block_buffers=1,
    )
    delta = torch.full((64, 64), 0.25)
    combo = Adapter(
        {"layers.0.proj.weight": delta, "layers.0.ple.weight": torch.ones(16, 64)}
    )

    loader.set_adapters([combo], [0.0])
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    x = torch.randn(2, 64)
    with use_block(shell.layers[0], loader):
        torch.testing.assert_close(shell.layers[0].proj(x), ref.layers[0].proj(x))

    loader.set_adapters([combo], [{"layers.0.proj": 1.0}])
    with use_block(shell.layers[0], loader):
        expected = torch.nn.functional.linear(x, ref.layers[0].proj.weight + delta)
        torch.testing.assert_close(shell.layers[0].proj(x), expected)

    loader.set_adapters([combo], [{"": 1.0, "layers.0.ple": 0.0}])
    with use_block(shell.layers[0], loader):
        torch.testing.assert_close(shell.layers[0].proj(x), expected)

    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([combo], [1.0])
    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([combo], [{"layers.0.ple": 0.5}])
    loader.close()


def test_model_loader_exclusive_cooling_tight_and_plentiful_ram(tmp_path: Path) -> None:
    """Resident cooling lets VRAM + RAM fit models larger than RAM alone, yet keeps them warm if RAM fits."""
    torch.manual_seed(8401)
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    ref.requires_grad_(False)
    ckpt = tmp_path / "m5.safetensors"
    save_file(ref.state_dict(), ckpt)
    idx = SafetensorsIndex.open(ckpt)
    x = torch.randn(2, 32)
    ref_out = x
    for blk in ref.blocks:
        ref_out = blk(ref_out)

    # 1. Tight RAM: 5 blocks (20 KiB total), VRAM holds 2 resident + 2 streaming slots (16 KiB),
    #    RAM holds ONLY 3 blocks (12 KiB < 20 KiB model!). Cooling resident blocks on load lets
    #    the 3 offloaded blocks evict them on Step 1 -> 0 disk reads on Steps 2..5!
    rt = GpuRuntime.create_fake()
    store_tight = HostStore(rt, max_pinned_bytes=3 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    loader = ModelLoader(shell, idx, store=store_tight, device="cpu", offload_blocks=shell.blocks)
    loader.load(max_vram_bytes=4 * 4096)
    assert loader.num_resident_blocks == 2 and loader.num_streamed_blocks == 3
    assert store_tight.stats.pinned_reserved_bytes == 3 * 4096

    def _run(m: nn.Module, ldr: ModelLoader[nn.Module]) -> torch.Tensor:
        h = x
        for blk in stream_blocks(m.blocks, ldr):  # type: ignore[arg-type]
            h = blk(h)
        return h

    torch.testing.assert_close(_run(shell, loader), ref_out)
    reads_after_step1 = store_tight.stats.disk_reads
    for _ in range(4):
        torch.testing.assert_close(_run(shell, loader), ref_out)
    assert store_tight.stats.disk_reads == reads_after_step1
    loader.close()

    # 2. Plentiful RAM: cooled resident weights stay warm -> unload + reload hits RAM with 0 disk reads.
    store_big = HostStore(rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    with torch.device("meta"):
        shell2 = nn.Module()
        shell2.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(5)])
    loader2 = ModelLoader(shell2, idx, store=store_big, device="cpu", offload_blocks=shell2.blocks)
    loader2.load(max_vram_bytes=None)
    reads_first = store_big.stats.disk_reads
    loader2.unload()
    loader2.load(max_vram_bytes=None)
    assert store_big.stats.disk_reads == reads_first
    loader2.close()


def test_model_loader_auto_pinned_reserve_tables_and_all_vram_skip(tmp_path: Path) -> None:
    """Auto pinned pre-growth skips RowStore-only offload_tables and all-VRAM models."""
    rt = GpuRuntime.create_fake()
    store_tbl = HostStore(rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    save_file({"weight": torch.randn(16, 32)}, tmp_path / "emb.safetensors")
    emb_idx = SafetensorsIndex.open(tmp_path / "emb.safetensors")
    with torch.device("meta"):
        emb = nn.Embedding(16, 32)
    tbl_loader = ModelLoader(emb, emb_idx, store=store_tbl, device="cpu", offload_tables=(emb,))
    tbl_loader.load(max_vram_bytes=tbl_loader.min_vram_bytes)
    assert store_tbl.stats.pinned_reserved_bytes == 0
    tbl_loader.close()

    # All-VRAM blocks (`max_vram_bytes=None`): only the transferred weights use chunks (no extra reserve).
    store_all = HostStore(rt, max_pinned_bytes=16 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    save_file({"blocks.0.weight": torch.randn(32, 32)}, tmp_path / "one.safetensors")
    one_idx = SafetensorsIndex.open(tmp_path / "one.safetensors")
    with torch.device("meta"):
        one_mod = nn.Module()
        one_mod.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False)])
    all_loader = ModelLoader(
        one_mod, one_idx, store=store_all, device="cpu", offload_blocks=one_mod.blocks
    )
    all_loader.load(max_vram_bytes=None)
    assert store_all.stats.pinned_reserved_bytes == 4096
    all_loader.close()


def test_model_loader_model_switch_unload_cools_into_pageable_and_admits_model_b_step1(
    tmp_path: Path,
) -> None:
    """Model A unload() cools weights so Model B enters pinned on Step 1 and demotes A to pageable."""
    torch.manual_seed(8402)
    wa = {f"blocks.{i}.weight": torch.randn(32, 32) for i in range(4)}
    wb = {f"blocks.{i}.weight": torch.randn(32, 32) for i in range(4)}
    save_file(wa, tmp_path / "ma.safetensors")
    save_file(wb, tmp_path / "mb.safetensors")
    idx_a = SafetensorsIndex.open(tmp_path / "ma.safetensors")
    idx_b = SafetensorsIndex.open(tmp_path / "mb.safetensors")

    rt = GpuRuntime.create_fake()
    store = HostStore(
        rt,
        max_pinned_bytes=4 * 4096,
        max_pageable_bytes=4 * 4096,
        chunk_bytes=4096,
    )
    with torch.device("meta"):
        mod_a = nn.Module()
        mod_a.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
        mod_b = nn.Module()
        mod_b.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])

    la = ModelLoader(mod_a, idx_a, store=store, device="cpu", offload_blocks=mod_a.blocks)
    lb = ModelLoader(mod_b, idx_b, store=store, device="cpu", offload_blocks=mod_b.blocks)

    la.load(max_vram_bytes=None)
    assert store.stats.num_pinned_entries == 4
    la.unload()

    # Loading B on Step 1 immediately enters pinned and demotes cooled A into pageable!
    lb.load(max_vram_bytes=None)
    assert store.stats.num_pinned_entries == 4
    assert store.stats.num_pageable_entries == 4
    assert store.stats.demotions == 4
    lb.unload()

    # Reloading A hits pageable (0 new disk reads) and promotes A back to pinned!
    reads_before = store.stats.disk_reads
    la.load(max_vram_bytes=None)
    assert store.stats.disk_reads == reads_before
    assert store.stats.promotions == 4
    for i in range(4):
        torch.testing.assert_close(mod_a.blocks[i].weight, wa[f"blocks.{i}.weight"])
    la.close()
    lb.close()


def test_default_ram_budgets_linux_zero_pageable() -> None:
    """On Linux, resolve_default_ram_budgets() allocates 80% pinned and 0 pageable."""
    import sys

    from piper_loader import resolve_default_ram_budgets

    pinned, pageable = resolve_default_ram_budgets()
    assert pinned > 0
    if sys.platform == "linux":
        assert pageable == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_model_loader_resident_blocks_not_re_reserved_after_tier_group_reclaim(
    tmp_path: Path,
) -> None:
    """Resident dense blocks reclaimed by set_tier_groups() must not inflate pinned reservation."""
    torch.manual_seed(8407)
    weights = {f"dense.{i}.weight": torch.randn(32, 32) for i in range(4)}  # 4 x 4 KiB
    weights["experts.w"] = torch.randn(3, 32, 32)  # 3 x 4 KiB
    ckpt = tmp_path / "moe.safetensors"
    save_file(weights, ckpt)
    idx = SafetensorsIndex.open(ckpt)

    # 6 x 4 KiB pinned budget: 4 resident dense blocks + 3 offloaded slices (7 > 6) triggers
    # set_tier_groups() reclaim of the 4 cooled dense blocks, leaving 4 warm empty chunks that
    # already cover all 3 offloaded slices without growing pinned_reserved_bytes to 6 chunks.
    rt = GpuRuntime.create_auto()
    store = HostStore(rt, max_pinned_bytes=6 * 4096, max_pageable_bytes=0, chunk_bytes=4096)
    with torch.device("meta"):
        model = nn.Module()
        model.dense = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
        model.experts = nn.Module()
        model.experts.register_buffer("w", torch.empty(3, 32, 32))

    loader = ModelLoader(
        model,
        idx,
        store=store,
        device="cuda:0",
        offload_slices=(model.experts,),
        max_active_slices=1,
    )
    try:
        loader.load(max_vram_bytes=loader.min_vram_bytes)
        assert store.stats.num_pinned_entries == 0
        assert store.stats.pinned_reserved_bytes == 4 * 4096
    finally:
        loader.close()
