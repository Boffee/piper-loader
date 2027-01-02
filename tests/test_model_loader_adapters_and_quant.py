"""Contract tests for `ModelLoader` tickets, adapter error recovery/versions, and quantized validation."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from piper_loader import (
    Adapter,
    CheckpointError,
    GpuRuntime,
    HostStore,
    ModelLoader,
    QuantizedWeightSpec,
    SafetensorsIndex,
    stream_blocks,
    use_block,
)
from tests._helpers import make_fake_host as _fake_host, save_file, transfer_one
from tests._model_loader_fixtures import ThreeBlockLinear as _ThreeBlockLinear


def _make_direct_trellis_spec(
    row_offsets: torch.Tensor,
    bitstream_bytes: int,
    path: Path,
    *,
    rows: int = 16,
    blocks: int = 1,
    block_size: int = 64,
    group_size: int = 64,
) -> QuantizedWeightSpec:
    from piper_kernels.weights import ConvRotTrellisTensor

    save_file(
        {
            "bitstreams": torch.zeros(bitstream_bytes, dtype=torch.uint8),
            "block_scales": torch.ones((rows, blocks), dtype=torch.uint8),
            "scale": torch.ones((rows, 1), dtype=torch.float32),
            "row_offsets": row_offsets.to(torch.int32),
        },
        path,
    )
    idx = SafetensorsIndex.open(path)
    return QuantizedWeightSpec(
        ConvRotTrellisTensor,
        {k: idx[k] for k in ("bitstreams", "block_scales", "scale", "row_offsets")},
        {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
        active_type=ConvRotTrellisTensor,
    )


def test_host_store_owns_ticket_rings_and_loaders_sync_only_own_tickets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TicketRing is internal to HostStore; loaders share per-device rings and sync only own tickets."""
    import piper_loader

    assert not hasattr(piper_loader, "TicketRing") and not hasattr(piper_loader._core, "TicketRing")

    rt, host = _fake_host()
    with torch.device("meta"):
        m_a, m_b = (
            nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)),
            nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)),
        )
    sd_a = {"0.weight": torch.randn(8, 8), "1.weight": torch.randn(8, 8)}
    sd_b = {"0.weight": torch.randn(8, 8), "1.weight": torch.randn(8, 8)}

    with pytest.raises(TypeError, match="tickets"):
        ModelLoader(m_a, sd_a, store=host, device="cpu", tickets=None)  # type: ignore[call-arg]

    # Shared HostStore assigns monotonic tickets across loaders on the same device.
    ldr_a = ModelLoader(
        m_a, sd_a, store=host, device="cpu", offload_blocks=(m_a[0], m_a[1]), num_block_buffers=1
    )
    ldr_b = ModelLoader(
        m_b, sd_b, store=host, device="cpu", offload_blocks=(m_b[0], m_b[1]), num_block_buffers=1
    )
    ldr_a.load(max_vram_bytes=ldr_a.min_vram_bytes)
    ldr_b.load(max_vram_bytes=ldr_b.min_vram_bytes)
    assert ldr_a.is_offloaded and ldr_b.is_offloaded

    # Warm m_a[0] and m_b[0] into pinned RAM (pass 1 stages via MailboxStager), then reload
    # each from pinned RAM so both loaders stamp distinct TicketRing tickets on the shared store.
    x = torch.randn(2, 8)

    def _run_two(mod: nn.Sequential, ldr: ModelLoader[nn.Sequential]) -> None:
        for blk in (mod[0], mod[1], mod[0]):
            with use_block(blk, ldr):
                _ = blk(x)

    _run_two(m_a, ldr_a)
    _run_two(m_b, ldr_b)
    assert ldr_a._guard.has_pending_tickets() and ldr_b._guard.has_pending_tickets()

    # Unloading ldr_a drains only ldr_a's own pending tickets via fused guard.drain_tickets(),
    # leaving ldr_b's pending tickets untouched.
    q0 = rt._get_fake_stats()["event_queries"]
    ldr_a.unload()
    q1 = rt._get_fake_stats()["event_queries"]
    assert not ldr_a._guard.has_pending_tickets() and ldr_b._guard.has_pending_tickets() and q1 > q0

    # Reloading resident-only syncs its H2D load inline in 1 fused FFI call (leaving 0 pending
    # tickets), so unloading again performs zero extra event queries.
    ldr_a.load()
    q2 = rt._get_fake_stats()["event_queries"]
    assert not ldr_a._guard.has_pending_tickets() and q2 > q1
    ldr_a.unload()
    assert rt._get_fake_stats()["event_queries"] == q2

    # Failed drain during unload() must NOT drop unretained GPU buffers or restore meta before
    # GPU quiescence, keeps vram_bytes honest, rejects load() while sync fails, and recovers once sync succeeds.
    retained_state = ldr_b._bound.blocks._state
    assert retained_state is not None
    monkeypatch.setattr(
        ldr_b._bound.blocks,
        "_drain_streams",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("injected drain_tickets failure")),
    )
    for op in (ldr_b.unload, lambda b=ldr_b: b.load(max_vram_bytes=b.min_vram_bytes)):
        with pytest.raises(RuntimeError, match="injected drain_tickets failure"):
            op()
        assert (
            not ldr_b.is_loaded
            and ldr_b._bound.blocks._state is retained_state
            and ldr_b.vram_bytes > 0
            and ldr_b._guard.has_pending_tickets()
        )

    monkeypatch.undo()
    ldr_b.load(max_vram_bytes=ldr_b.min_vram_bytes)
    new_state = ldr_b._bound.blocks._state
    assert ldr_b.is_loaded and new_state is not None and new_state is not retained_state
    _run_two(m_b, ldr_b)
    ldr_b.close()
    assert m_b[0].weight.device.type == "meta" and ldr_b.vram_bytes == 0 and not ldr_b._guard.has_pending_tickets()
    assert rt._get_fake_stats()["event_queries"] > q2

    ldr_a.close()
    del retained_state, new_state, op, ldr_a, ldr_b, host
    gc.collect()
    st = rt._get_fake_stats()
    assert st["events_created"] > 0 and st["events_created"] == st["events_destroyed"]


def test_failed_adapter_apply_still_tracks_and_drains_stamped_tickets() -> None:
    """Mid-merge exceptions leave resident loads already synced and streamed loads tracked for unload()."""
    rt, host = _fake_host()
    with torch.device("meta"):
        mod = nn.Sequential(nn.Linear(8, 1, bias=False))
    ldr = ModelLoader(mod, {"0.weight": torch.randn(1, 8)}, store=host, device="cpu").load()

    # Resident load uses fused synchronize=True: H2D is already synced before _validate_update_shape raises.
    bad_lora = Adapter({"0.lora_A.weight": torch.randn(2, 8), "0.lora_B.weight": torch.randn(4, 2)})
    queries_before = rt._get_fake_stats()["event_queries"]
    with pytest.raises(ValueError, match="would expand target shape"):
        ldr.set_adapters([bad_lora], [1.0])
    assert rt._get_fake_stats()["event_queries"] > queries_before
    assert not ldr._guard.has_pending_tickets()
    ldr.close()

    # Offloaded block uses fused async guard=self._guard: mid-merge exception after H2D still
    # retains the stamped ticket on EntryGuard until unload() drains it.
    with torch.device("meta"):
        mod_off = nn.Sequential(
            nn.Linear(8, 1, bias=False), nn.Linear(8, 1, bias=False), nn.Linear(8, 1, bias=False)
        )
    ldr_off = ModelLoader(
        mod_off,
        {f"{i}.weight": torch.randn(1, 8) for i in range(3)},
        store=host,
        device="cpu",
        offload_blocks=(mod_off[0], mod_off[1], mod_off[2]),
        num_block_buffers=1,
    )
    ldr_off.load(max_vram_bytes=ldr_off.min_vram_bytes)
    assert ldr_off.is_offloaded and ldr_off.num_resident_blocks == 0
    ldr_off.set_adapters([bad_lora], [1.0])
    with pytest.raises(ValueError, match="would expand target shape"), use_block(mod_off[0], ldr_off):
        pass
    assert ldr_off._guard.has_pending_tickets()
    queries_before_unload = rt._get_fake_stats()["event_queries"]
    ldr_off.unload()
    assert not ldr_off._guard.has_pending_tickets()
    assert rt._get_fake_stats()["event_queries"] > queries_before_unload
    ldr_off.close()


def test_register_cached_distinguishes_reopened_and_distinct_files_and_o1_unregister(
    tmp_path: Path,
) -> None:
    _, host = _fake_host()
    p1 = tmp_path / "a.safetensors"
    p2 = tmp_path / "b.safetensors"
    t1 = torch.full((4, 4), 1.0)
    t2 = torch.full((4, 4), 2.0)
    save_file({"w": t1}, p1)
    save_file({"w": t2}, p2)

    idx1a = SafetensorsIndex.open(p1)
    idx1b = SafetensorsIndex.open(p1)
    w1a = host._register_cached_file(idx1a["w"])
    w1b = host._register_cached_file(idx1b["w"])
    assert w1a == w1b  # Same OS file identity deduplicates even across separate opens!

    del idx1a, idx1b
    gc.collect()
    idx2 = SafetensorsIndex.open(p2)
    w2 = host._register_cached_file(idx2["w"])
    assert w2 != w1a  # Distinct file at identical offset never collides on recycled Python id()!
    dst = torch.empty_like(t2)
    transfer_one(host, w2, dst, stream=1)
    torch.testing.assert_close(dst, t2)

    # _unregister removes the cached entry so reading the old wid fails and re-registering yields a fresh wid.
    host._unregister(w1a)
    with pytest.raises(ValueError, match="unknown EntryId"):
        host._read_cpu_tensor(w1a, dtype=t1.dtype, shape=tuple(t1.shape))
    w1_re = host._register_cached_file(SafetensorsIndex.open(p1)["w"])
    assert w1_re != w1a
    torch.testing.assert_close(host._read_cpu_tensor(w1_re, dtype=t1.dtype, shape=tuple(t1.shape)), t1)


def test_set_adapters_recovers_resident_weights_and_mailbox_after_restore_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If MailboxStager restoration fails after resident refresh, retrying old adapters restores weights & mailbox."""
    _, host = _fake_host()

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(8, 8, bias=False)
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(2)])
            self.requires_grad_(False)

    base_head = torch.eye(8)
    sd = {
        "head.weight": base_head.clone(),
        "blocks.0.weight": torch.randn(8, 8),
        "blocks.1.weight": torch.randn(8, 8),
    }
    with torch.device("meta"):
        shell = _Net()
    ldr = ModelLoader(
        shell, sd, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=1
    )
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    assert ldr.is_offloaded

    new_head = torch.full((8, 8), 5.0)
    pool = ldr._bound.blocks.stream_pool
    assert pool is not None
    orig_setup = pool.open_mailbox
    fail_once = True

    def _boom_once(*args: object, **kwargs: object) -> None:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("injected mailbox restore failure")
        orig_setup(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pool, "open_mailbox", _boom_once)
    with pytest.raises(RuntimeError, match="injected mailbox restore failure"):
        ldr.set_adapters([Adapter(values={"head.weight": new_head})], [1.0])

    # Retrying previous (empty) adapters must NOT no-op: it restores base resident weight and mailbox.
    ldr.set_adapters([])
    torch.testing.assert_close(shell.head.weight.data, base_head)
    assert pool._mailbox is not None and pool._mailbox.is_open
    ldr.close()


def test_quantized_layout_sig_separates_storage_shapes_and_meta_swap_and_failed_adapter_rollback(
    tmp_path: Path,
) -> None:
    """Verify Findings 2.2, 2.3, 2.4, and 2.5 on deterministic fake runtime."""

    from piper_kernels.weights import QuantizedWeight, WeightCapabilities

    class _FakeActiveTensor(QuantizedWeight):
        tensor_data_names = ("dense",)
        tensor_attribute_names = ()

        @staticmethod
        def __new__(cls, dense: torch.Tensor) -> _FakeActiveTensor:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(dense.shape), dtype=dense.dtype, device=dense.device
            )
            obj.dense = dense
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

    class _FakeQuantWrapper(QuantizedWeight):
        tensor_data_names = ("packed",)
        tensor_attribute_names = ()
        optional_tensor_attribute_names = ("fill",)

        @staticmethod
        def __new__(cls, packed: torch.Tensor, *, fill: float = 0.0) -> _FakeQuantWrapper:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(packed.shape), dtype=packed.dtype, device=packed.device
            )
            obj.packed = packed
            obj.fill = fill
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

        @property
        def capabilities(self) -> WeightCapabilities:
            return WeightCapabilities(direct_execution=True, addmm_update=False, add_update=False)

        def empty_active(self, target_type: type[torch.Tensor], *, device: torch.device | str) -> torch.Tensor:
            assert target_type is _FakeActiveTensor
            return _FakeActiveTensor(torch.empty((8, 8), dtype=torch.float32, device=device))

        def transcode(
            self,
            target_type: type[torch.Tensor] | None = None,
            *,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if out is None:
                assert target_type is _FakeActiveTensor
                out = self.empty_active(target_type, device=self.device)
            assert isinstance(out, _FakeActiveTensor)
            out.dense.fill_(self.fill)
            return out

    # 1) Explicit `active_type` transcoding counted in full_vram_bytes,
    #    AND offloaded blocks with different compressed payload sizes get distinct layout_sigs!
    class _FourQBlocks(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(4)])
            self.opt = nn.Linear(8, 8, bias=False)
            self.opt.weight = nn.Parameter(torch.empty(8, 8, device="meta"), requires_grad=False)
            self.requires_grad_(False)

    _, host = _fake_host()
    m = _FourQBlocks()
    spec0 = QuantizedWeightSpec(
        _FakeQuantWrapper,
        {"packed": torch.zeros(16, dtype=torch.uint8)},
        {"fill": 1.0},
        active_type=_FakeActiveTensor,
    )
    spec1 = QuantizedWeightSpec(
        _FakeQuantWrapper,
        {"packed": torch.zeros(32, dtype=torch.uint8)},
        {"fill": 2.0},
        active_type=_FakeActiveTensor,
    )
    loader = ModelLoader(
        m,
        {
            "blocks.0.weight": spec0,
            "blocks.1.weight": spec1,
            "blocks.2.weight": spec0,
            "blocks.3.weight": spec1,
            "opt.weight": None,
        },
        store=host,
        device="cpu",
        offload_blocks=(m.blocks,),
        num_block_buffers=1,
    )
    # Active target is (8, 8) float32 = 256B each; raw is 16B and 32B (padded to 64B in
    # streaming slabs, unpadded when resident).
    assert loader.min_vram_bytes == (64 + 256) + (64 + 256)
    assert loader.full_vram_bytes == 2 * ((16 + 256) + (32 + 256))
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert loader.is_offloaded

    # Streaming block 0 then block 1 must NOT overflow block 0's 16B slot with block 1's 32B payload!
    with use_block(m.blocks[0], loader):
        assert isinstance(m.blocks[0].weight, _FakeActiveTensor)
        assert float(m.blocks[0].weight.dense[0, 0].item()) == 1.0
    with use_block(m.blocks[1], loader):
        assert isinstance(m.blocks[1].weight, _FakeActiveTensor)
        assert float(m.blocks[1].weight.dense[0, 0].item()) == 2.0

    # 2) Swapping a QuantizedWeightSpec adapter on an is_meta slot to a second QuantizedWeightSpec must cleanly
    #    re-materialize instead of routing into _apply_quantized_terms!
    qa = QuantizedWeightSpec(_FakeQuantWrapper, {"packed": torch.full((16,), 7, dtype=torch.uint8)}, {})
    qb = QuantizedWeightSpec(_FakeQuantWrapper, {"packed": torch.full((16,), 9, dtype=torch.uint8)}, {})
    loader.set_adapters([Adapter(values={"opt.weight": qa})], [1.0])
    assert isinstance(m.opt.weight, _FakeQuantWrapper)
    assert int(m.opt.weight.packed[0].item()) == 7
    loader.set_adapters([Adapter(values={"opt.weight": qb})], [1.0])
    assert isinstance(m.opt.weight, _FakeQuantWrapper)
    assert int(m.opt.weight.packed[0].item()) == 9

    # 3) Failed resident set_adapters must NOT commit the failed plan (retrying still raises, recovery works!).
    bad = Adapter({"opt.weight": torch.randn(3, 3)})
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([bad], [1.0])
    # Retrying the same bad adapter must still raise (not silently short-circuit on cached version!).
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([bad], [1.0])
    # Recovering to empty adapters restores meta cleanly!
    loader.set_adapters([])
    assert m.opt.weight.device.type == "meta"


def test_direct_trellis_validates_row_offsets_and_rejects_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct 4-bit ConvRotTrellisTensor execution validates row_offsets and catches disk mutation."""
    from piper_kernels.weights import ConvRotTrellisTensor

    rows, in_f = 16, 64
    valid_ro = torch.arange(0, (rows + 1) * 24, 24, dtype=torch.int32)
    valid_bytes = int(valid_ro[-1].item())
    non_mono = torch.tensor([0, 24, 0] + [24 * i for i in range(3, rows + 1)])
    bad_cases: list[tuple[str, torch.Tensor, int, str]] = [
        ("oob_capacity", valid_ro, valid_bytes - 4, "shorter than row_offsets"),
        ("non_monotonic", non_mono, valid_bytes, "multiples of 4"),
        ("unaligned_width", torch.arange(0, (rows + 1) * 18, 18, dtype=torch.int32), rows * 18, "multiples of 4"),
        ("below_2bpw", torch.arange(0, (rows + 1) * 4, 4, dtype=torch.int32), (rows + 1) * 4, "multiples of 4"),
        ("above_6bpw", torch.arange(0, (rows + 1) * 64, 64, dtype=torch.int32), (rows + 1) * 64, "multiples of 4"),
        ("negative_base", valid_ro - 24, valid_bytes, "non-negative"),
    ]

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    # 1. Every malformed direct-execution Trellis weight must fail closed on resident & streamed load.
    for tag, bad_ro, nbytes, match in bad_cases:
        good_spec, bad_spec = (
            _make_direct_trellis_spec(valid_ro, valid_bytes, tmp_path / f"{tag}_good.safetensors"),
            _make_direct_trellis_spec(bad_ro, nbytes, tmp_path / f"{tag}_bad.safetensors"),
        )
        for offloaded in (False, True):
            with torch.device("meta"):
                shell = _ThreeBlockLinear(in_f, rows)
            with ModelLoader(
                shell,
                {
                    "blocks.0.weight": good_spec,
                    "blocks.1.weight": good_spec,
                    "blocks.2.weight": bad_spec,
                },
                store=host,
                device="cpu",
                offload_blocks=shell.blocks,
                num_block_buffers=1,
            ) as loader:
                assert not offloaded or loader.min_vram_bytes < loader.full_vram_bytes
                with pytest.raises(ValueError, match=match):
                    loader.load(max_vram_bytes=loader.min_vram_bytes if offloaded else None)
                assert not loader.is_loaded

        # Malformed quantized meta adapter must also fail closed immediately on set_adapters().
        with torch.device("meta"):
            ad_shell = _ThreeBlockLinear(in_f, rows)
        with ModelLoader(
            ad_shell,
            {"blocks.0.weight": good_spec, "blocks.1.weight": good_spec, "blocks.2.weight": None},
            store=host,
            device="cpu",
            offload_blocks=ad_shell.blocks,
            num_block_buffers=1,
        ) as ad_ldr:
            with pytest.raises(ValueError, match=match):
                ad_ldr.set_adapters([Adapter(values={"blocks.2.weight": bad_spec})])
            assert not ad_ldr.is_loaded

    # 2. Valid resident load validates once per weight and performs zero CPU reads during forward.
    p0, p1 = tmp_path / "valid_0.safetensors", tmp_path / "valid_1.safetensors"
    s0, s1 = (
        _make_direct_trellis_spec(valid_ro, valid_bytes, p0),
        _make_direct_trellis_spec(valid_ro, valid_bytes, p1),
    )
    read_calls = 0
    orig_read = host._read_cpu_tensor

    def _counting_read(
        weight_id: int, *, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> torch.Tensor:
        nonlocal read_calls
        read_calls += 1
        return orig_read(weight_id, dtype=dtype, shape=shape)

    monkeypatch.setattr(host, "_read_cpu_tensor", _counting_read)
    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f, rows)
    loader = ModelLoader(
        shell,
        {"blocks.0.weight": s0, "blocks.1.weight": s1},
        store=host,
        device="cpu",
        offload_blocks=shell.blocks,
    )
    loader.load(max_vram_bytes=None)
    assert read_calls == 2
    for blk in shell.blocks[:2]:
        with use_block(blk, loader):
            assert isinstance(blk.weight, ConvRotTrellisTensor)
    assert read_calls == 2
    loader.unload()
    host.clear_idle()

    # 3. Mutating row_offsets in place between unload/reload (with cold RAM) fails closed
    # both when mtime is preserved (same-tick overwrite -> ValueError) and when mtime changes
    # (cached DirectFileReader handle -> CheckpointError).
    st_orig = p1.stat()
    _make_direct_trellis_spec(torch.zeros(rows + 1, dtype=torch.int32), valid_bytes, p1)
    for dt_ns, exc_type, msg in (
        (0, ValueError, "multiples of 4"),
        (1_000_000_000, CheckpointError, "changed on disk"),
    ):
        os.utime(p1, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns + dt_ns))
        with pytest.raises(exc_type, match=msg):
            loader.load(max_vram_bytes=None)
        assert not loader.is_loaded


def test_model_loader_quantized_meta_adapter_zero_leak_and_zero_capture_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #6: QuantizedWeightSpec meta adapter registers/validates once at step boundary (zero leak & capture I/O)."""
    from piper_kernels.weights import ConvRotInt8Tensor

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    valid_ro = torch.arange(0, 17 * 24, 24, dtype=torch.int32)
    t_spec = _make_direct_trellis_spec(valid_ro, int(valid_ro[-1].item()), tmp_path / "meta_tr.safetensors")
    q_spec = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    with torch.device("meta"):
        m_meta = _ThreeBlockLinear(in_f=64, rows=16)
    ldr = ModelLoader(
        m_meta,
        {"blocks.0.weight": None, "blocks.1.weight": None, "blocks.2.weight": t_spec},
        store=host,
        device="cpu",
        offload_blocks=(m_meta.blocks,),
        num_block_buffers=1,
    )
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)

    read_calls = 0
    orig_read = host._read_cpu_tensor

    def _cnt_read(wid: int, *, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        nonlocal read_calls
        read_calls += 1
        return orig_read(wid, dtype=dtype, shape=shape)

    monkeypatch.setattr(host, "_read_cpu_tensor", _cnt_read)
    ldr.set_adapters([Adapter(values={"blocks.0.weight": q_spec, "blocks.1.weight": t_spec})], [1.0])
    assert read_calls == 1
    wid_mark = host._register(torch.zeros(1))
    host._unregister(wid_mark)

    rt._raw.set_fake_capturing(True)
    for _ in range(3):
        for blk in stream_blocks(m_meta.blocks, ldr):
            assert blk.weight is not None
    rt._raw.set_fake_capturing(False)
    assert read_calls == 1
    wid_after = host._register(torch.zeros(1))
    host._unregister(wid_after)
    assert wid_after == wid_mark + 1
    ldr.close()


def test_model_loader_set_adapters_failure_does_not_leak_wids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed `set_adapters()` unregisters newly allocated adapter entries on apply error."""
    from piper_kernels.weights import ConvRotInt8Tensor
    from piper_loader.checkpoint import WeightSource

    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    q_spec = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    q_adapter = Adapter(values={"blocks.0.weight": q_spec})

    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f=64, rows=16)
    ldr = ModelLoader(
        shell,
        {
            "blocks.0.weight": None,
            "blocks.1.weight": torch.randn((16, 64)),
            "blocks.2.weight": torch.randn((16, 64)),
        },
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,
    )
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)

    registered: list[int] = []
    orig_reg = host._register

    def _track_reg(src: WeightSource) -> int:
        wid = orig_reg(src)
        registered.append(wid)
        return wid

    monkeypatch.setattr(host, "_register", _track_reg)

    orig_apply = ldr._bound.blocks.apply_adapter_change
    failed_once = False

    def _boom_apply(*args: object, **kwargs: object) -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("boom during adapter apply")
        orig_apply(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ldr._bound.blocks, "apply_adapter_change", _boom_apply)
    with pytest.raises(RuntimeError, match="boom during adapter apply"):
        ldr.set_adapters([q_adapter], [1.0])
    assert len(registered) > 0
    for wid in registered:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._raw.get_entry_bytes(wid)
    ldr.close()


def test_model_loader_preload_adapters_swap_dedup_and_load_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-load `set_adapters()` deduplicates, unregisters replaced wids, and survives `load()` rollback."""
    from piper_kernels.weights import ConvRotInt8Tensor

    host = HostStore(GpuRuntime.create_fake(), max_pinned_bytes=8 << 20, max_pageable_bytes=0)
    q_spec = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    q_adapter = Adapter(values={"blocks.0.weight": q_spec})
    delta_adapter = Adapter({"blocks.1.weight": torch.ones((16, 64))})

    with torch.device("meta"):
        shell = _ThreeBlockLinear(in_f=64, rows=16)
    ldr = ModelLoader(
        shell,
        {
            "blocks.0.weight": None,
            "blocks.1.weight": torch.randn((16, 64)),
            "blocks.2.weight": torch.randn((16, 64)),
        },
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,
    )

    registered: list[int] = []
    orig_reg = host._register
    monkeypatch.setattr(host, "_register", lambda src: (registered.append(w := orig_reg(src)) or w))

    # Pre-load swap unregisters superseded adapter wids and deduplicates identical repeat calls.
    ldr.set_adapters([delta_adapter], [1.0])
    delta_wids = list(registered)
    assert len(delta_wids) == 1 and ldr.adapter_version == 1
    ldr.set_adapters([delta_adapter], [1.0])
    assert len(registered) == 1 and ldr.adapter_version == 1

    registered.clear()
    ldr.set_adapters([q_adapter], [1.0])
    q_wids = list(registered)
    assert len(q_wids) > 0 and ldr.adapter_version == 2
    for wid in delta_wids:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._raw.get_entry_bytes(wid)

    # Failed load() rolls back GPU state while preserving pre-configured adapter plan for retry.
    with pytest.raises(ValueError, match="max_vram_bytes"):
        ldr.load(max_vram_bytes=0)
    assert not ldr.is_loaded and ldr.adapter_version == 2

    orig_blocks_load = ldr._bound.blocks.load
    failed_load = False

    def _boom_load(*args: object, **kwargs: object) -> None:
        nonlocal failed_load
        if not failed_load:
            failed_load = True
            raise RuntimeError("boom during blocks load")
        orig_blocks_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ldr._bound.blocks, "load", _boom_load)
    with pytest.raises(RuntimeError, match="boom during blocks load"):
        ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    assert not ldr.is_loaded and ldr.adapter_version == 2 and shell.blocks[0].weight.device.type == "meta"

    # Retry succeeds with q_adapter active; close() unregisters its owned wids cleanly.
    ldr.load(max_vram_bytes=ldr.min_vram_bytes)
    assert ldr.is_loaded and ldr.adapter_version == 2
    with use_block(shell.blocks[0], ldr):
        assert isinstance(shell.blocks[0].weight, ConvRotInt8Tensor)
    ldr.close()
    for wid in q_wids:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._raw.get_entry_bytes(wid)


def test_adapter_version_deduplicates_and_increments_monotonically(tmp_path: Path) -> None:
    """Adapter version deduplicates active plans, increments monotonically, and distinguishes reshaped FileTensors."""
    _, host = _fake_host()
    with torch.device("meta"):
        mod = nn.Sequential(nn.Linear(8, 8, bias=False))
    base = torch.zeros((8, 8))
    ldr = ModelLoader(mod, {"0.weight": base}, store=host, device="cpu").load()
    assert ldr.adapter_version == 0

    d1 = torch.ones((8, 8))
    d2 = torch.full((8, 8), 2.0)
    a1 = Adapter({"0.weight": d1})
    a2 = Adapter({"0.weight": d2})

    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_version == 1
    torch.testing.assert_close(mod[0].weight.detach(), torch.full((8, 8), 0.5))

    # Identical active plan is a no-op with the same version.
    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_version == 1

    # Clearing returns to version 0; re-applying a1 gets a fresh monotonic version (never reusing 1).
    ldr.set_adapters([])
    assert ldr.adapter_version == 0
    ldr.set_adapters([a1], [0.5])
    assert ldr.adapter_version == 2

    # Swapping to a2 advances version and updates weights cleanly.
    ldr.set_adapters([a2], [1.0])
    assert ldr.adapter_version == 3
    torch.testing.assert_close(mod[0].weight.detach(), d2)

    # Distinct reshaped views of the same backing FileTensor must NOT deduplicate as a no-op.
    ckpt = tmp_path / "reshaped_adapter.safetensors"
    raw = torch.arange(64, dtype=torch.float32)
    save_file({"w": raw}, ckpt)
    sl = SafetensorsIndex.open(ckpt)["w"]
    r_4x16 = Adapter(values={"0.weight": sl.reshape(4, 16)})
    r_8x8 = Adapter(values={"0.weight": sl.reshape(8, 8)})

    ldr.set_adapters([r_4x16])
    assert ldr.adapter_version == 4 and tuple(mod[0].weight.shape) == (4, 16)
    ldr.set_adapters([r_8x8])
    assert ldr.adapter_version == 5 and tuple(mod[0].weight.shape) == (8, 8)
    torch.testing.assert_close(mod[0].weight.detach(), raw.reshape(8, 8))
    ldr.close()


def test_quantized_probe_active_target_fails_fast_on_bad_active_type() -> None:
    """Broken `active_type` transcode probes must fail fast instead of silently under-counting VRAM."""
    from piper_kernels.weights import QuantizedWeight

    class _UnsupportedActive(QuantizedWeight):
        tensor_data_names = ("dense",)
        tensor_attribute_names = ()

        @staticmethod
        def __new__(cls, dense: torch.Tensor) -> _UnsupportedActive:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(dense.shape), dtype=dense.dtype, device=dense.device
            )
            obj.dense = dense
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

    class _BrokenTranscodeWeight(QuantizedWeight):
        tensor_data_names = ("packed",)
        tensor_attribute_names = ()

        @staticmethod
        def __new__(cls, packed: torch.Tensor) -> _BrokenTranscodeWeight:
            obj = torch.Tensor._make_wrapper_subclass(
                cls, tuple(packed.shape), dtype=packed.dtype, device=packed.device
            )
            obj.packed = packed
            return obj

        def empty_active(
            self, target_type: type[torch.Tensor], *, device: torch.device | str | None = None
        ) -> torch.Tensor:
            del target_type, device
            raise ValueError("unsupported active_type transcode target")

        def _validate_storage_for_export(self) -> None:
            pass

    _, host = _fake_host()
    spec = QuantizedWeightSpec(
        _BrokenTranscodeWeight,
        {"packed": torch.zeros((4, 8), dtype=torch.uint8)},
        {},
        active_type=_UnsupportedActive,
    )
    with torch.device("meta"):
        mod = nn.Sequential(nn.Linear(8, 4, bias=False))
    with pytest.raises(ValueError, match="unsupported active_type transcode target"):
        ModelLoader(mod, {"0.weight": spec}, store=host, device="cpu")
    assert host.stats.num_pinned_entries == 0 and host.stats.num_pageable_entries == 0

