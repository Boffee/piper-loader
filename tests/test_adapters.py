"""Contract tests for `Adapter(deltas=..., values=...)` and complete-value replacements."""

from __future__ import annotations

import gc
import weakref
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
    stream_blocks,
    use_block,
)
from tests._helpers import GPU, make_fake_host as _fake_host, save_file


class _SimpleBlock(nn.Module):
    def __init__(self, dim: int, *, opt_gate: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)
        if opt_gate:
            self.gate = nn.Parameter(torch.empty((dim, dim), device="meta"), requires_grad=False)
        else:
            self.gate = None
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        out = self.fc2(h)
        if self.gate is not None and self.gate.device.type != "meta":
            out = out + torch.nn.functional.linear(h, self.gate)
        return out


class _DitWithProjOut(nn.Module):
    """Minimal DiT-like shell with resident `embed`/`proj_out` and offloaded `blocks`."""

    def __init__(
        self,
        dim: int = 16,
        n_blocks: int = 3,
        *,
        dtype: torch.dtype = torch.float32,
        opt_gate: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False).to(dtype)
        self.blocks = nn.ModuleList(
            [_SimpleBlock(dim, opt_gate=opt_gate).to(dtype) for _ in range(n_blocks)]
        )
        self.proj_out = nn.Linear(dim, dim, bias=True).to(dtype)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, loader: ModelLoader | None = None) -> torch.Tensor:
        h = self.embed(x)
        for blk in stream_blocks(self.blocks, loader):
            h = h + blk(h)
        w = self.proj_out.weight
        b = self.proj_out.bias
        if w.ndim == 3:
            # Multi-head bank `[N, O, I]` + `[N, O]` bias -> `[N, B, O]`
            out = torch.einsum("bi,noi->nbo", h, w)
            if b is not None:
                out = out + b.unsqueeze(1)
            return out
        return self.proj_out(h)


def test_adapter_init_validation_and_deltas_vs_values_separation() -> None:
    from piper_kernels.weights import ConvRotInt8Tensor

    empty = Adapter()
    assert empty.allow_partial_targets is False
    assert empty.name == ""

    named = Adapter(
        {"a.weight": torch.zeros(4, 4)},
        values={"b.weight": torch.ones(4, 4)},
        allow_partial_targets=True,
        name="combo",
    )
    assert named.allow_partial_targets is True
    assert named.name == "combo"

    # Same target can have both a complete `value` and a `lora` pair in one Adapter.
    same_target = Adapter(
        {
            "head.lora_A.weight": torch.randn(2, 8),
            "head.lora_B.weight": torch.randn(8, 2),
        },
        values={"head.weight": torch.randn(3, 8, 8)},
    )
    assert same_target.name == ""

    # Quantized weights are rejected in `deltas` and accepted (both Spec & live Tensor) in `values`.
    qw = ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    qspec = QuantizedWeightSpec.from_weight(qw)
    with pytest.raises(ValueError, match="cannot be quantized"):
        Adapter({"head.weight": qspec})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="cannot be quantized"):
        Adapter({"head.weight": qw})
    assert Adapter(values={"head.weight": qspec}) is not None
    assert Adapter(values={"head.weight": qw}) is not None

    # LoRA suffixes rejected in `values`.
    for bad_key in ("h.lora_A.weight", "h.lora_B.weight", "h.alpha"):
        with pytest.raises(ValueError, match="LoRA suffix"):
            Adapter(values={bad_key: torch.zeros(4, 4)})

    # Full-rank delta and value cannot collide on the same key in one Adapter.
    with pytest.raises(ValueError, match="both deltas and values"):
        Adapter({"head.weight": torch.zeros(4, 4)}, values={"head.weight": torch.ones(4, 4)})

    # Type & key validation.
    with pytest.raises(TypeError, match="deltas must be a Mapping"):
        Adapter([("a", torch.zeros(2))])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="values must be a Mapping"):
        Adapter(values=[("a", torch.zeros(2))])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="allow_partial_targets"):
        Adapter(allow_partial_targets=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="name must be a str"):
        Adapter(name=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty strings"):
        Adapter({"": torch.zeros(2)})
    with pytest.raises(ValueError, match="non-empty strings"):
        Adapter(values={"": torch.zeros(2)})
    with pytest.raises(TypeError, match="Tensor or FileTensor"):
        Adapter({"a.weight": 123})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="Tensor, FileTensor, or QuantizedWeightSpec"):
        Adapter(values={"a.weight": 123})  # type: ignore[dict-item]


def test_resident_value_replacement_shapes_dtypes_and_strength() -> None:
    torch.manual_seed(7101)
    dim = 16
    ref = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.bfloat16)
    base_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    _, host = _fake_host()

    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.bfloat16)
    loader = ModelLoader(shell, base_sd, store=host, device="cpu", offload_blocks=(shell.blocks,))
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    bank_w = torch.randn((4, dim, dim), dtype=torch.float32)
    bank_b = torch.randn((4, dim), dtype=torch.float32)
    ad_bank = Adapter(values={"proj_out.weight": bank_w, "proj_out.bias": bank_b})

    loader.set_adapters([ad_bank], [0.5])
    assert shell.proj_out.weight.shape == (4, dim, dim)
    assert shell.proj_out.weight.dtype is torch.float32  # preserves source dtype
    assert shell.proj_out.bias.shape == (4, dim)
    torch.testing.assert_close(shell.proj_out.weight.data, bank_w * 0.5)
    torch.testing.assert_close(shell.proj_out.bias.data, bank_b * 0.5)

    # Strength == 0.0 disables value replacement and restores concrete base weight & dtype.
    loader.set_adapters([ad_bank], [0.0])
    assert shell.proj_out.weight.shape == (dim, dim)
    assert shell.proj_out.weight.dtype is torch.bfloat16
    torch.testing.assert_close(shell.proj_out.weight.data, base_sd["proj_out.weight"])

    # Arbitrary non-trailing shape changes on resident weights (vocab resize / expanded channels).
    resized_embed = torch.randn((dim + 6, dim), dtype=torch.bfloat16)
    expanded_in = torch.randn((dim, dim + 4), dtype=torch.bfloat16)
    loader.set_adapters([Adapter(values={"embed.weight": resized_embed, "proj_out.weight": expanded_in})])
    assert shell.embed.weight.shape == (dim + 6, dim)
    assert shell.proj_out.weight.shape == (dim, dim + 4)
    torch.testing.assert_close(shell.embed.weight.data, resized_embed)
    torch.testing.assert_close(shell.proj_out.weight.data, expanded_in)
    loader.close()


def test_resident_value_order_independent_composition_conflicts_and_tied_aliases() -> None:
    torch.manual_seed(7109)
    dim = 16
    ref = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.bfloat16)
    base_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    _, host = _fake_host()

    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.bfloat16)
    loader = ModelLoader(shell, base_sd, store=host, device="cpu", offload_blocks=(shell.blocks,))
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    bank_w = torch.randn((4, dim, dim), dtype=torch.float32)
    lora_a = torch.randn((4, dim), dtype=torch.float32) * 0.1
    lora_b = torch.randn((dim, 4), dtype=torch.float32) * 0.1
    row_delta = torch.randn((1, dim), dtype=torch.float32) * 0.05
    ad_bank = Adapter(values={"proj_out.weight": bank_w})
    ad_lora = Adapter({"proj_out.lora_A.weight": lora_a, "proj_out.lora_B.weight": lora_b})
    ad_delta = Adapter({"proj_out.weight": row_delta})

    expected_bank = bank_w * 0.75 + 0.5 * (lora_b @ lora_a) + 0.25 * row_delta
    loader.set_adapters([ad_lora, ad_delta, ad_bank], [0.5, 0.25, 0.75])
    out_order_1 = shell.proj_out.weight.data.clone()
    loader.set_adapters([ad_bank, ad_lora, ad_delta], [0.75, 0.5, 0.25])
    out_order_2 = shell.proj_out.weight.data.clone()
    torch.testing.assert_close(out_order_1, expected_bank, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_order_2, expected_bank, rtol=1e-5, atol=1e-5)

    # Same-adapter `value` + `lora` on the same parameter also applies value first, then lora.
    combo = Adapter(
        {"proj_out.lora_A.weight": lora_a, "proj_out.lora_B.weight": lora_b},
        values={"proj_out.weight": bank_w},
    )
    loader.set_adapters([combo], [0.5])
    torch.testing.assert_close(
        shell.proj_out.weight.data, bank_w * 0.5 + 0.5 * (lora_b @ lora_a), rtol=1e-5, atol=1e-5
    )

    # Conflicting active `values` raise ValueError; inactive (`strength == 0.0`) does not.
    ad_bank_2 = Adapter(values={"proj_out.weight": torch.ones((2, dim, dim))})
    with pytest.raises(ValueError, match="Conflicting active complete-value"):
        loader.set_adapters([ad_bank, ad_bank_2], [1.0, 1.0])
    loader.set_adapters([ad_bank, ad_bank_2], [0.0, 1.0])
    assert shell.proj_out.weight.shape == (2, dim, dim)
    loader.close()

    # Tied resident parameters: alias replacement preserves tie and catches alias conflict.
    class _Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(8, 8, bias=False)
            self.lm_head = nn.Linear(8, 8, bias=False)
            self.lm_head.weight = self.embed.weight
            self.requires_grad_(False)

    tied = _Tied()
    tied_loader = ModelLoader(tied, {"embed.weight": torch.randn(8, 8)}, store=host, device="cpu")
    tied_loader.load()
    ext_vocab = torch.randn(12, 8)
    tied_loader.set_adapters([Adapter(values={"lm_head.weight": ext_vocab})])
    assert tied.lm_head.weight is tied.embed.weight and tied.embed.weight.shape == (12, 8)
    torch.testing.assert_close(tied.embed.weight.data, ext_vocab)
    with pytest.raises(ValueError, match="Conflicting active complete-value"):
        tied_loader.set_adapters(
            [Adapter(values={"embed.weight": ext_vocab, "lm_head.weight": ext_vocab})]
        )
    tied_loader.close()


def test_value_float8_nonfloat_and_strength_restrictions() -> None:
    torch.manual_seed(7102)
    _, host = _fake_host()

    class _MixedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_fp8 = nn.Parameter(torch.empty((8, 8), dtype=torch.float8_e4m3fn), requires_grad=False)
            self.w_bf16 = nn.Parameter(torch.empty((8, 8), dtype=torch.bfloat16), requires_grad=False)
            self.meta_fp8 = nn.Parameter(
                torch.empty((8, 8), dtype=torch.float8_e4m3fn, device="meta"), requires_grad=False
            )
            self.register_buffer("idx_buf", torch.zeros(4, dtype=torch.int32))
            self.requires_grad_(False)

    base_fp8 = torch.randn((8, 8), dtype=torch.float32).to(torch.float8_e4m3fn)
    base_bf16 = torch.randn((8, 8), dtype=torch.bfloat16)
    base_idx = torch.tensor([1, 2, 3, 4], dtype=torch.int32)

    mod = _MixedMod()
    loader = ModelLoader(
        mod,
        {
            "w_fp8": base_fp8,
            "w_bf16": base_bf16,
            "meta_fp8": None,
            "idx_buf": base_idx,
        },
        store=host,
        device="cpu",
    ).load()

    # 1) Replacing float8 base with bf16 value + additive delta succeeds!
    rep_bf16 = torch.randn((8, 8), dtype=torch.bfloat16)
    delta_bf16 = torch.randn((8, 8), dtype=torch.bfloat16) * 0.1
    loader.set_adapters([Adapter({"w_fp8": delta_bf16}), Adapter(values={"w_fp8": rep_bf16})])
    assert mod.w_fp8.dtype is torch.bfloat16
    torch.testing.assert_close(mod.w_fp8.data, rep_bf16 + delta_bf16)

    # 2) Replacing bf16 base with float8 value and int32 buffer at strength == 1.0 succeeds!
    rep_fp8 = torch.randn((8, 8), dtype=torch.float32).to(torch.float8_e4m3fn)
    rep_idx = torch.tensor([9, 8, 7, 6], dtype=torch.int32)
    ad_nonscalable = Adapter(values={"w_bf16": rep_fp8, "idx_buf": rep_idx})
    loader.set_adapters([ad_nonscalable], [1.0])
    assert mod.w_bf16.dtype is torch.float8_e4m3fn
    assert torch.equal(mod.w_bf16.data.view(torch.uint8), rep_fp8.view(torch.uint8))
    assert torch.equal(mod.idx_buf, rep_idx)

    # 3) strength != 1.0 on float8 or int32 value raises ValueError upfront.
    with pytest.raises(ValueError, match=r"requires strength == 1\.0"):
        loader.set_adapters([Adapter(values={"w_bf16": rep_fp8})], [0.5])
    with pytest.raises(ValueError, match=r"requires strength == 1\.0"):
        loader.set_adapters([Adapter(values={"idx_buf": rep_idx})], [0.5])

    # 4) Stacking additive delta onto a float8 value (including ROCm float8_e4m3fnuz) raises ValueError.
    with pytest.raises(ValueError, match="float8"):
        loader.set_adapters([Adapter(values={"w_bf16": rep_fp8}), Adapter({"w_bf16": delta_bf16})])
    rep_fnuz = torch.randn((8, 8), dtype=torch.float32).to(torch.float8_e4m3fnuz)
    loader.set_adapters([Adapter(values={"w_bf16": rep_fnuz})], [1.0])
    assert mod.w_bf16.dtype is torch.float8_e4m3fnuz
    with pytest.raises(ValueError, match=r"requires strength == 1\.0"):
        loader.set_adapters([Adapter(values={"w_bf16": rep_fnuz})], [0.5])
    with pytest.raises(ValueError, match="float8"):
        loader.set_adapters([Adapter(values={"w_bf16": rep_fnuz}), Adapter({"w_bf16": delta_bf16})])
    loader.set_adapters([])

    # 5) Additive delta onto a meta float8 target raises ValueError.
    with pytest.raises(ValueError, match="float8"):
        loader.set_adapters([Adapter({"meta_fp8": delta_bf16})])
    loader.set_adapters([])
    assert mod.w_fp8.dtype is torch.float8_e4m3fn
    assert mod.w_bf16.dtype is torch.bfloat16
    assert torch.equal(mod.idx_buf, base_idx)
    loader.close()


def _make_trellis_spec(path: Path) -> QuantizedWeightSpec:
    from piper_kernels.weights import ConvRotTrellisTensor

    ro = torch.arange(0, 17 * 24, 24, dtype=torch.int32)
    save_file(
        {
            "bitstreams": torch.zeros(int(ro[-1].item()), dtype=torch.uint8),
            "block_scales": torch.ones((16, 1), dtype=torch.uint8),
            "scale": torch.ones((16, 1), dtype=torch.float32),
            "row_offsets": ro,
        },
        path,
    )
    tr_idx = SafetensorsIndex.open(path)
    return QuantizedWeightSpec(
        ConvRotTrellisTensor,
        {k: tr_idx[k] for k in ("bitstreams", "block_scales", "scale", "row_offsets")},
        {"block_size": 64, "group_size": 64, "dtype": torch.bfloat16},
        active_type=ConvRotTrellisTensor,
    )


def _make_cpu_updatable_quant(raw: torch.Tensor) -> QuantizedWeightSpec:
    from piper_kernels.weights import QuantizedWeight, WeightCapabilities

    class _CpuUpdatableQuant(QuantizedWeight):
        tensor_data_names = ("raw",)
        tensor_attribute_names = ()

        @staticmethod
        def __new__(cls, t: torch.Tensor) -> _CpuUpdatableQuant:
            obj = torch.Tensor._make_wrapper_subclass(cls, tuple(t.shape), dtype=t.dtype, device=t.device)
            obj.raw = t
            return obj

        def _validate_storage_for_export(self) -> None:
            pass

        @property
        def capabilities(self) -> WeightCapabilities:
            return WeightCapabilities(direct_execution=True, addmm_update=True, add_update=True)

        def addmm_(
            self,
            mat1: torch.Tensor,
            mat2: torch.Tensor,
            *,
            beta: float = 1.0,
            alpha: float = 1.0,
            **kwargs: object,
        ) -> _CpuUpdatableQuant:
            del kwargs
            self.raw.addmm_(mat1, mat2, beta=beta, alpha=alpha)
            return self

        def add_(self, other: torch.Tensor, *, alpha: float = 1.0) -> _CpuUpdatableQuant:
            self.raw.add_(other, alpha=alpha)
            return self

    return QuantizedWeightSpec.from_weight(_CpuUpdatableQuant(raw.clone()))


def test_resident_quantized_value_replacement_and_lora_stacking(tmp_path: Path) -> None:
    from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

    torch.manual_seed(7103)
    _, host = _fake_host()

    class _HeadMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(64, 16, bias=False).to(torch.bfloat16)
            self.requires_grad_(False)

    base_bf16 = torch.randn((16, 64), dtype=torch.bfloat16)
    q_raw = torch.randn((16, 64), dtype=torch.bfloat16)
    q_updatable_spec = _make_cpu_updatable_quant(q_raw)
    q_int8_1 = ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    q_int8_2 = ConvRotInt8Tensor.from_hp(torch.randn((32, 64), dtype=torch.bfloat16), group_size=64)
    trellis_spec = _make_trellis_spec(tmp_path / "tr.safetensors")

    mod = _HeadMod()
    loader = ModelLoader(mod, {"head.weight": base_bf16}, store=host, device="cpu").load()

    with pytest.raises(ValueError, match=r"requires strength == 1\.0"):
        loader.set_adapters([Adapter(values={"head.weight": QuantizedWeightSpec.from_weight(q_int8_1)})], [0.5])

    lora_a = torch.randn((4, 64), dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn((16, 4), dtype=torch.bfloat16) * 0.05
    delta_full = torch.randn((16, 64), dtype=torch.bfloat16) * 0.02
    ad_q = Adapter(values={"head.weight": q_updatable_spec})
    ad_lora = Adapter({"head.lora_A.weight": lora_a, "head.lora_B.weight": lora_b})
    ad_delta = Adapter({"head.weight": delta_full})

    loader.set_adapters([ad_lora, ad_delta, ad_q], [1.0, 0.5, 1.0])
    merged_order_1 = mod.head.weight.as_storage()[0]["raw"].clone()  # type: ignore[attr-defined]
    loader.set_adapters([ad_q, ad_lora, ad_delta], [1.0, 1.0, 0.5])
    merged_order_2 = mod.head.weight.as_storage()[0]["raw"].clone()  # type: ignore[attr-defined]
    torch.testing.assert_close(merged_order_1, merged_order_2)
    expected_q = q_raw.clone().addmm_(lora_b, lora_a, alpha=1.0).add_(delta_full, alpha=0.5)
    torch.testing.assert_close(merged_order_1, expected_q)

    # Shape-changing quantized value (live ConvRotInt8Tensor normalized to QuantizedWeightSpec!).
    loader.set_adapters([Adapter(values={"head.weight": q_int8_2})], [1.0])
    assert isinstance(mod.head.weight, ConvRotInt8Tensor) and mod.head.weight.shape == (32, 64)
    st_q2, _ = q_int8_2.as_storage()
    assert loader.vram_bytes == sum(int(t.numel() * t.element_size()) for t in st_q2.values())

    with pytest.raises(ValueError, match="does not support LoRA merge"):
        loader.set_adapters([Adapter(values={"head.weight": trellis_spec}), ad_lora], [1.0, 1.0])
    loader.set_adapters([])
    assert type(mod.head.weight.data) is torch.Tensor and mod.head.weight.shape == (16, 64)
    torch.testing.assert_close(mod.head.weight.data, base_bf16)
    loader.close()

    # Quantized base (Trellis) -> plain bf16 value + LoRA -> revert lazily to Trellis base!
    mod_q = _HeadMod()
    q_loader = ModelLoader(mod_q, {"head.weight": trellis_spec}, store=host, device="cpu")
    q_loader.set_adapters([Adapter(values={"head.weight": base_bf16}), ad_lora], [1.0, 1.0])
    q_loader.load()
    torch.testing.assert_close(mod_q.head.weight.data, base_bf16 + (lora_b @ lora_a), rtol=1e-2, atol=1e-2)
    q_loader.set_adapters([])
    assert isinstance(mod_q.head.weight, ConvRotTrellisTensor)
    q_loader.close()


def _setup_vram_lifecycle_fixture(
    tmp_path: Path,
) -> tuple[_DitWithProjOut, SafetensorsIndex, Adapter, Adapter, int, int]:
    dim = 16
    ref = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
    save_file({k: v.detach().clone() for k, v in ref.state_dict().items()}, tmp_path / "base.safetensors")
    base_idx = SafetensorsIndex.open(tmp_path / "base.safetensors")
    big_w = torch.randn((8, dim, dim), dtype=torch.float32)
    big_b = torch.randn((8, dim), dtype=torch.float32)
    small_w = torch.randn((dim, dim), dtype=torch.float16)
    save_file({"proj_out.weight": big_w, "proj_out.bias": big_b}, tmp_path / "big.safetensors")
    save_file({"proj_out.weight": small_w}, tmp_path / "small.safetensors")
    big_idx = SafetensorsIndex.open(tmp_path / "big.safetensors")
    small_idx = SafetensorsIndex.open(tmp_path / "small.safetensors")
    ad_big = Adapter(
        values={"proj_out.weight": big_idx["proj_out.weight"], "proj_out.bias": big_idx["proj_out.bias"]}
    )
    ad_small = Adapter(values={"proj_out.weight": small_idx["proj_out.weight"]})
    return ref, base_idx, ad_big, ad_small, big_w.nbytes + big_b.nbytes, small_w.nbytes


def test_resident_1x_vram_lazy_base_allocation_and_vram_bytes(tmp_path: Path) -> None:
    torch.manual_seed(7104)
    ref, base_idx, ad_big, ad_small, big_bytes, small_w_bytes = _setup_vram_lifecycle_fixture(tmp_path)
    _, host = _fake_host()
    with torch.device("meta"):
        shell = _DitWithProjOut(dim=16, n_blocks=2, dtype=torch.float32)
    loader = ModelLoader(shell, base_idx, store=host, device="cpu", offload_blocks=(shell.blocks,))
    base_full_vram = loader.full_vram_bytes
    base_w_bytes, base_b_bytes = ref.proj_out.weight.nbytes, ref.proj_out.bias.nbytes
    expected_vram_big = base_full_vram - base_w_bytes - base_b_bytes + big_bytes

    # 1) set_adapters([ad_big]) before load() skips reading & allocating base proj_out.weight/bias.
    loader.set_adapters([ad_big])
    loader.load(max_vram_bytes=None)
    assert loader.vram_bytes == expected_vram_big
    assert host.stats.disk_reads == 7  # 5 unreplaced base + 2 big replacement (0 base proj_out reads!)
    big_w_ref = weakref.ref(shell.proj_out.weight.data)

    # 2) Swapping value A -> value B drops value A, skips base weight, lazily restores base bias.
    reads_before = host.stats.disk_reads
    loader.set_adapters([ad_small])
    gc.collect()
    assert big_w_ref() is None
    assert host.stats.disk_reads == reads_before + 2
    assert loader.vram_bytes == base_full_vram - base_w_bytes + small_w_bytes
    assert shell.proj_out.weight.dtype is torch.float16
    torch.testing.assert_close(shell.proj_out.bias.data, ref.proj_out.bias.data)
    small_w_ref = weakref.ref(shell.proj_out.weight.data)

    # 3) Removing value lazily restores base proj_out.weight (1 disk read) & frees small_w.
    reads_before = host.stats.disk_reads
    loader.set_adapters([])
    gc.collect()
    assert small_w_ref() is None
    assert host.stats.disk_reads == reads_before + 1
    assert loader.vram_bytes == base_full_vram
    torch.testing.assert_close(shell.proj_out.weight.data, ref.proj_out.weight.data)

    # 4) Switching from loaded base -> value frees base buffer (1x VRAM!).
    base_w_ref = weakref.ref(shell.proj_out.weight.data)
    loader.set_adapters([ad_big])
    gc.collect()
    assert base_w_ref() is None
    assert loader.vram_bytes == expected_vram_big
    loader.close()


def test_resident_value_unload_reload_error_recovery_and_meta_device(tmp_path: Path) -> None:
    torch.manual_seed(7110)
    ref, base_idx, ad_big, _, big_bytes, _ = _setup_vram_lifecycle_fixture(tmp_path)
    _, host = _fake_host()
    with torch.device("meta"):
        shell = _DitWithProjOut(dim=16, n_blocks=2, dtype=torch.float32)
    loader = ModelLoader(shell, base_idx, store=host, device="cpu", offload_blocks=(shell.blocks,))
    base_full_vram = loader.full_vram_bytes
    expected_vram_big = (
        base_full_vram - ref.proj_out.weight.nbytes - ref.proj_out.bias.nbytes + big_bytes
    )

    loader.set_adapters([ad_big])
    loader.load(max_vram_bytes=None)
    rep_ref = weakref.ref(shell.proj_out.weight.data)
    loader.unload()
    gc.collect()
    assert rep_ref() is None
    assert shell.proj_out.weight.device.type == "meta" and shell.proj_out.weight.shape == (16, 16)
    assert shell.proj_out.weight.dtype is torch.float32

    # Reload keeps active value adapter.
    loader.load(max_vram_bytes=None)
    assert shell.proj_out.weight.shape == (8, 16, 16) and loader.vram_bytes == expected_vram_big

    # Mid-merge error recovery: bad LoRA stacked on value fails, retry raises, clear restores base.
    bad_lora = Adapter({"proj_out.lora_A.weight": torch.randn(4, 99), "proj_out.lora_B.weight": torch.randn(16, 4)})
    loader.set_adapters([])
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([ad_big, bad_lora])
    with pytest.raises((ValueError, RuntimeError)):
        loader.set_adapters([ad_big, bad_lora])
    loader.set_adapters([])
    assert shell.proj_out.weight.shape == (16, 16) and loader.vram_bytes == base_full_vram
    torch.testing.assert_close(shell.proj_out.weight.data, ref.proj_out.weight.data)
    loader.close()

    # device="meta" updates meta shapes/dtypes and simulated vram_bytes on load() and set_adapters().
    with torch.device("meta"):
        meta_shell = _DitWithProjOut(dim=16, n_blocks=2, dtype=torch.float32)
    meta_ldr = ModelLoader(
        meta_shell, base_idx, store=host, device="meta", offload_blocks=(meta_shell.blocks,)
    )
    meta_ldr.set_adapters([ad_big])
    meta_ldr.load(max_vram_bytes=None)
    assert meta_shell.proj_out.weight.device.type == "meta" and meta_shell.proj_out.weight.shape == (8, 16, 16)
    assert meta_ldr.vram_bytes == expected_vram_big
    meta_ldr.set_adapters([])
    assert meta_shell.proj_out.weight.shape == (16, 16) and meta_ldr.vram_bytes == base_full_vram
    meta_ldr.close()


def test_offloaded_concrete_value_slot_reuse_and_vram_resize(tmp_path: Path) -> None:
    torch.manual_seed(7105)
    dim = 16
    ref = _DitWithProjOut(dim=dim, n_blocks=3, dtype=torch.float32, opt_gate=True)
    save_file(
        {k: v.detach().clone() for k, v in ref.state_dict().items() if v.device.type != "meta"},
        tmp_path / "off.safetensors",
    )
    idx = SafetensorsIndex.open(tmp_path / "off.safetensors")
    weights: dict[str, object] = {k: idx[k] for k in idx}
    for i in range(3):
        weights[f"blocks.{i}.gate"] = None

    rep_fc1 = torch.randn((dim, dim), dtype=torch.float32)
    save_file({"blocks.0.fc1.weight": rep_fc1}, tmp_path / "rep_fc1.safetensors")
    rep_idx = SafetensorsIndex.open(tmp_path / "rep_fc1.safetensors")
    lora_a = torch.randn((4, dim), dtype=torch.float32) * 0.1
    lora_b = torch.randn((dim, 4), dtype=torch.float32) * 0.1
    gate_val = torch.randn((dim, dim), dtype=torch.float32) * 0.2

    _, host = _fake_host()
    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=3, dtype=torch.float32, opt_gate=True)
    loader = ModelLoader(
        shell,
        weights,  # type: ignore[arg-type]
        store=host,
        device="cpu",
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,  # All 3 blocks share ONE streaming slot!
    )
    ad_stream = Adapter(
        {"blocks.0.fc1.lora_A.weight": lora_a, "blocks.0.fc1.lora_B.weight": lora_b},
        values={"blocks.0.fc1.weight": rep_idx["blocks.0.fc1.weight"], "blocks.0.gate": gate_val},
    )
    loader.set_adapters([ad_stream], [0.5])
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    ref_mod = _DitWithProjOut(dim=dim, n_blocks=3, dtype=torch.float32, opt_gate=True)
    ref_mod.load_state_dict(ref.state_dict())
    ref_mod.blocks[0].fc1.weight.copy_(rep_fc1 * 0.5 + 0.5 * (lora_b @ lora_a))
    ref_mod.blocks[0].gate = nn.Parameter(gate_val * 0.5, requires_grad=False)

    x = torch.randn((3, dim), dtype=torch.float32)
    # Stream block 0 -> block 1 -> block 2 on ONE shared slot: block 1 & 2 MUST see their own base weights!
    torch.testing.assert_close(shell(x, loader=loader), ref_mod(x), rtol=1e-5, atol=1e-5)
    with use_block(shell.blocks[1], loader):
        torch.testing.assert_close(shell.blocks[1].fc1.weight.data, ref.blocks[1].fc1.weight.data)
        assert shell.blocks[1].gate is not None and shell.blocks[1].gate.device.type == "meta"

    # Grow to pinned while adapter is active -> newly pinned blocks keep exact values; clear restores base.
    loader.load(max_vram_bytes=None)
    torch.testing.assert_close(shell(x, loader=loader), ref_mod(x), rtol=1e-5, atol=1e-5)
    loader.set_adapters([])
    torch.testing.assert_close(shell(x, loader=loader), ref(x), rtol=1e-5, atol=1e-5)
    loader.close()


def test_offloaded_concrete_value_static_boundary_fail_fast() -> None:
    from piper_kernels.weights import ConvRotInt8Tensor

    torch.manual_seed(7111)
    dim = 16
    ref = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
    base_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    _, host = _fake_host()

    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
    loader = ModelLoader(
        shell, base_sd, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=1
    )
    q_spec = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    bad_adapters = (
        Adapter(values={"blocks.0.fc1.weight": torch.randn((2, dim, dim), dtype=torch.float32)}),
        Adapter(values={"blocks.0.fc1.weight": torch.randn((dim, dim), dtype=torch.bfloat16)}),
        Adapter(values={"blocks.0.fc1.weight": q_spec}),
    )

    # Rejected pre-load, while resident (max_vram_bytes=None), AND while streamed (min_vram_bytes)!
    for bad in bad_adapters:
        with pytest.raises(ValueError, match="offloaded concrete parameter"):
            loader.set_adapters([bad])
    loader.load(max_vram_bytes=None)
    for bad in bad_adapters:
        with pytest.raises(ValueError, match="offloaded concrete parameter"):
            loader.set_adapters([bad])
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    for bad in bad_adapters:
        with pytest.raises(ValueError, match="offloaded concrete parameter"):
            loader.set_adapters([bad])
    assert loader.is_loaded
    loader.close()

    # Offloaded concrete quantized weight rejects plain value replacement.
    class _QBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(64, 16, bias=False).to(torch.bfloat16)])

    with torch.device("meta"):
        q_shell = _QBlk()
    q_ldr = ModelLoader(
        q_shell, {"blocks.0.weight": q_spec}, store=host, device="cpu", offload_blocks=(q_shell.blocks,)
    )
    with pytest.raises(ValueError, match="offloaded concrete parameter"):
        q_ldr.set_adapters([Adapter(values={"blocks.0.weight": torch.randn((16, 64), dtype=torch.bfloat16)})])
    q_ldr.close()


def test_value_adapters_cool_resident_unsupported_kinds_and_zero_wid_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piper_kernels.weights import ConvRotInt8Tensor

    torch.manual_seed(7108)
    _, host = _fake_host()

    class _HybridKinds(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(64, 16, bias=False).to(torch.bfloat16)
            self.experts = nn.Module()
            self.experts.register_buffer("up", torch.empty((4, 32), dtype=torch.uint8))
            self.table_mod = nn.Embedding(8, 16)
            self.requires_grad_(False)

    save_file(
        {
            "head.weight": torch.randn((16, 64), dtype=torch.bfloat16),
            "experts.up": torch.randint(0, 255, (4, 32), dtype=torch.uint8),
            "table_mod.weight": torch.randn((8, 16), dtype=torch.float32),
        },
        tmp_path / "kinds.safetensors",
    )
    save_file(
        {"head.weight": torch.randn((2, 16, 64), dtype=torch.bfloat16)},
        tmp_path / "val_head.safetensors",
    )
    idx = SafetensorsIndex.open(tmp_path / "kinds.safetensors")
    val_idx = SafetensorsIndex.open(tmp_path / "val_head.safetensors")

    with torch.device("meta"):
        shell = _HybridKinds()
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device="cpu",
        offload_slices=(shell.experts,),
        offload_tables=(shell.table_mod,),
    )

    # 1) Value adapter replaces resident weight shape cleanly and stays cached/cooled in RAM.
    ad_val = Adapter(values={"head.weight": val_idx["head.weight"]})
    loader.set_adapters([ad_val])
    loader.load(max_vram_bytes=None)
    assert shell.head.weight.shape == (2, 16, 64)
    assert host.stats.num_pinned_entries >= 1

    # 2) offload_slices and offload_tables reject active `values` unless disabled or partial.
    ad_slice = Adapter(values={"experts.up": torch.zeros((4, 32), dtype=torch.uint8)})
    ad_table = Adapter(values={"table_mod.weight": torch.zeros((8, 16), dtype=torch.float32)})
    with pytest.raises(ValueError, match="offload_slices"):
        loader.set_adapters([ad_slice], [1.0])
    with pytest.raises(ValueError, match="offload_tables"):
        loader.set_adapters([ad_table], [1.0])
    loader.set_adapters([ad_slice, ad_table], [0.0, 0.0])
    loader.set_adapters(
        [
            Adapter(values={"experts.up": torch.zeros((4, 32), dtype=torch.uint8)}, allow_partial_targets=True),
            Adapter(values={"table_mod.weight": torch.zeros((8, 16), dtype=torch.float32)}, allow_partial_targets=True),
        ],
        [1.0, 1.0],
    )

    # 3) Both quantized AND plain CPU tensor values/deltas unregister all owned wids on swap/close.
    registered: list[int] = []
    orig_reg = host._register
    monkeypatch.setattr(host, "_register", lambda src: (registered.append(w := orig_reg(src)) or w))

    q_spec = QuantizedWeightSpec.from_weight(
        ConvRotInt8Tensor.from_hp(torch.randn((16, 64), dtype=torch.bfloat16), group_size=64)
    )
    loader.set_adapters([Adapter(values={"head.weight": q_spec})], [1.0])
    assert registered
    loader.set_adapters([])
    for leaked_wid in registered:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._raw.get_entry_bytes(leaked_wid)

    registered.clear()
    loader.set_adapters(
        [
            Adapter(
                {
                    "head.lora_A.weight": torch.randn((4, 64), dtype=torch.bfloat16),
                    "head.lora_B.weight": torch.randn((16, 4), dtype=torch.bfloat16),
                },
                values={"head.weight": torch.randn((3, 16, 64), dtype=torch.bfloat16)},
            )
        ],
        [1.0],
    )
    assert len(registered) == 3
    loader.set_adapters([])
    for leaked_wid in registered:
        with pytest.raises(ValueError, match="unknown EntryId"):
            host._read_cpu_tensor(leaked_wid, dtype=torch.bfloat16, shape=(1,))
    loader.close()


def test_offloaded_plain_value_zero_capture_registration_and_no_stager_invalidation() -> None:
    torch.manual_seed(7112)
    dim = 16
    rt = GpuRuntime.create_fake()
    host = HostStore(rt, max_pinned_bytes=8 << 20, max_pageable_bytes=0)

    ref = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
    base_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    rep_w = torch.randn((dim, dim), dtype=torch.float32)

    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
    loader = ModelLoader(
        shell, base_sd, store=host, device="cpu", offload_blocks=(shell.blocks,), num_block_buffers=1
    )
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    loader.set_adapters([Adapter(values={"blocks.0.fc1.weight": rep_w})], [1.0])

    # Pre-registered plain CPU value performs ZERO HostStore registrations during capture!
    wid_mark = host._register(torch.zeros(1))
    host._unregister(wid_mark)
    rt._raw.set_fake_capturing(True)
    x = torch.randn((2, dim), dtype=torch.float32)
    for _ in range(2):
        _ = shell(x, loader=loader)
    rt._raw.set_fake_capturing(False)
    wid_after = host._register(torch.zeros(1))
    host._unregister(wid_after)
    assert wid_after == wid_mark + 1
    loader.close()

    # Bounce-fallback mode (no mapped pinned UVA) still invalidates idle slots cleanly across set_adapters().
    rt._raw.set_fake_fail_register_mapped_host(True)
    try:
        with torch.device("meta"):
            shell2 = _DitWithProjOut(dim=dim, n_blocks=2, dtype=torch.float32)
        loader2 = ModelLoader(
            shell2,
            base_sd,
            store=host,
            device="cpu",
            offload_blocks=(shell2.blocks,),
            num_block_buffers=1,
        )
        loader2.load(max_vram_bytes=loader2.min_vram_bytes)
        assert loader2.is_offloaded
        with use_block(shell2.blocks[0], loader2):
            torch.testing.assert_close(shell2.blocks[0].fc1.weight.data, ref.blocks[0].fc1.weight.data)
        misses_before = loader2.block_stats.misses
        loader2.set_adapters([Adapter(values={"blocks.0.fc1.weight": rep_w})], [1.0])
        loader2.set_adapters([])
        # Idle slot was invalidated across set_adapters -> re-stages cleanly!
        with use_block(shell2.blocks[0], loader2):
            torch.testing.assert_close(shell2.blocks[0].fc1.weight.data, ref.blocks[0].fc1.weight.data)
        assert loader2.block_stats.misses == misses_before + 1
        loader2.close()
    finally:
        rt._raw.set_fake_fail_register_mapped_host(False)


def _compile_blocks_with_counts(blocks: nn.ModuleList) -> list[int]:
    import torch._inductor.compile_fx

    counts = [0] * len(blocks)
    for i in range(len(blocks)):

        def _make_backend(blk_idx: int):
            def _backend(gm, example_inputs):
                counts[blk_idx] += 1
                return torch._inductor.compile_fx.compile_fx(gm, example_inputs)

            return _backend

        blocks[i].compile(backend=_make_backend(i), fullgraph=True, dynamic=True)
    return counts


@GPU
def test_gpu_resident_value_shape_and_quant_swap_zero_block_recompiles(tmp_path: Path) -> None:
    """Swapping resident `proj_out` across base / 3-D bank / quantized value causes 0 block recompiles."""
    from piper_kernels.weights import ConvRotInt8Tensor

    torch._dynamo.reset()
    torch.manual_seed(7106)
    device, dim = torch.device("cuda"), 64

    ref = _DitWithProjOut(dim=dim, n_blocks=4, dtype=torch.bfloat16)
    save_file({k: v.detach().cpu() for k, v in ref.state_dict().items()}, tmp_path / "gpu_dit.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "gpu_dit.safetensors")
    host = HostStore(GpuRuntime.create_auto(), max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)

    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=4, dtype=torch.bfloat16)
    loader = ModelLoader(shell, idx, store=host, device=device, offload_blocks=(shell.blocks,))
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    compile_counts = _compile_blocks_with_counts(shell.blocks)

    ref_gpu = ref.to(device)
    x = torch.randn((3, dim), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        torch.testing.assert_close(shell(x, loader=loader), ref_gpu(x), rtol=2e-2, atol=2e-2)
    assert compile_counts == [1, 1, 1, 1]

    # 1) Swap resident `proj_out` to 3-D multi-head bank `[4, dim, dim]` + stacked 2-D LoRA.
    bank_w = torch.randn((4, dim, dim), dtype=torch.bfloat16) * 0.1
    bank_b = torch.randn((4, dim), dtype=torch.bfloat16) * 0.05
    lora_a = torch.randn((4, dim), dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn((dim, 4), dtype=torch.bfloat16) * 0.05
    ad_bank = Adapter(values={"proj_out.weight": bank_w, "proj_out.bias": bank_b})
    ad_lora = Adapter({"proj_out.lora_A.weight": lora_a, "proj_out.lora_B.weight": lora_b})

    loader.set_adapters([ad_lora, ad_bank], [1.0, 1.0])
    assert shell.proj_out.weight.shape == (4, dim, dim)
    with torch.inference_mode():
        y_bank = shell(x, loader=loader)
        h = ref_gpu.embed(x)
        for blk in ref_gpu.blocks:
            h = h + blk(h)
        exp_bank = (
            torch.einsum("bi,noi->nbo", h, (bank_w + (lora_b @ lora_a)).to(device))
            + bank_b.to(device).unsqueeze(1)
        )
        torch.testing.assert_close(y_bank, exp_bank, rtol=2e-2, atol=2e-2)
    assert compile_counts == [1, 1, 1, 1]

    # 2) Swap resident `proj_out` to quantized `ConvRotInt8Tensor` + stacked LoRA (both orders).
    q_head = ConvRotInt8Tensor.from_hp(torch.randn((dim, dim), dtype=torch.bfloat16) * 0.1, group_size=64)
    ad_q = Adapter(values={"proj_out.weight": QuantizedWeightSpec.from_weight(q_head)})
    loader.set_adapters([ad_q, ad_lora], [1.0, 1.0])
    assert isinstance(shell.proj_out.weight, ConvRotInt8Tensor)
    with torch.inference_mode():
        y_q1 = shell(x, loader=loader)
        assert y_q1.shape == (3, dim) and torch.isfinite(y_q1).all()
    loader.set_adapters([ad_lora, ad_q], [1.0, 1.0])
    with torch.inference_mode():
        torch.testing.assert_close(shell(x, loader=loader), y_q1)
    assert compile_counts == [1, 1, 1, 1]

    # 3) Revert back to base -> exact match & ZERO recompiles!
    loader.set_adapters([])
    with torch.inference_mode():
        torch.testing.assert_close(shell(x, loader=loader), ref_gpu(x), rtol=2e-2, atol=2e-2)
    assert compile_counts == [1, 1, 1, 1]
    loader.close()


@GPU
def test_gpu_cuda_graph_streamed_concrete_value_and_resident_bank(tmp_path: Path) -> None:
    """CUDA Graph capture & replay with streamed concrete `value` + LoRA and resident 3-D bank."""
    torch.manual_seed(7107)
    device = torch.device("cuda")
    dim = 32

    ref = _DitWithProjOut(dim=dim, n_blocks=4, dtype=torch.bfloat16)
    save_file({k: v.detach().cpu() for k, v in ref.state_dict().items()}, tmp_path / "g.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "g.safetensors")

    rep_fc1 = torch.randn((dim, dim), dtype=torch.bfloat16) * 0.1
    lora_a = torch.randn((4, dim), dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn((dim, 4), dtype=torch.bfloat16) * 0.05
    bank_w = torch.randn((3, dim, dim), dtype=torch.bfloat16) * 0.1
    bank_b = torch.randn((3, dim), dtype=torch.bfloat16) * 0.05

    ad = Adapter(
        {"blocks.0.fc1.lora_A.weight": lora_a, "blocks.0.fc1.lora_B.weight": lora_b},
        values={
            "blocks.0.fc1.weight": rep_fc1,
            "proj_out.weight": bank_w,
            "proj_out.bias": bank_b,
        },
    )

    rt = GpuRuntime.create_auto()
    host = HostStore(rt, max_pinned_bytes=64 * 1024 * 1024, max_pageable_bytes=0)
    with torch.device("meta"):
        shell = _DitWithProjOut(dim=dim, n_blocks=4, dtype=torch.bfloat16)
    loader = ModelLoader(
        shell,
        idx,
        store=host,
        device=device,
        offload_blocks=(shell.blocks,),
        num_block_buffers=1,
    )
    loader.set_adapters([ad], [1.0])
    loader.load(max_vram_bytes=loader.min_vram_bytes)

    x_buf = torch.randn((2, dim), device=device, dtype=torch.bfloat16)
    out_buf = torch.empty((3, 2, dim), device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        # Warmup once before capture.
        out_buf.copy_(shell(x_buf, loader=loader))
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf.copy_(shell(x_buf, loader=loader))

        # Exact GPU reference.
        ref_gpu = ref.to(device)
        ref_gpu.blocks[0].fc1.weight.copy_((rep_fc1 + (lora_b @ lora_a)).to(device))
        ref_gpu.proj_out.weight = nn.Parameter(bank_w.to(device), requires_grad=False)
        ref_gpu.proj_out.bias = nn.Parameter(bank_b.to(device), requires_grad=False)

        for _ in range(3):
            fresh = torch.randn((2, dim), device=device, dtype=torch.bfloat16)
            x_buf.copy_(fresh)
            graph.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_buf, ref_gpu(fresh), rtol=2e-2, atol=2e-2)

    del graph
    loader.close()


def test_resident_value_adapter_cooled_for_step1_eviction(tmp_path: Path) -> None:
    """Resident complete-value and replaced FileTensor adapters are cooled for Step-1 eviction."""
    torch.manual_seed(8404)
    w_base = torch.randn(32, 32, dtype=torch.float32)  # 4096 B
    w_val = torch.randn(32, 32, dtype=torch.float32)  # 4096 B
    w_rival = torch.randn(32, 32, dtype=torch.float32)  # 4096 B
    save_file({"weight": w_base}, tmp_path / "base.safetensors")
    save_file({"weight": w_val}, tmp_path / "val.safetensors")
    save_file({"rival": w_rival}, tmp_path / "rival.safetensors")
    idx_base = SafetensorsIndex.open(tmp_path / "base.safetensors")
    idx_val = SafetensorsIndex.open(tmp_path / "val.safetensors")
    idx_rival = SafetensorsIndex.open(tmp_path / "rival.safetensors")

    # Pinned holds 1 weight (4096 B), pageable holds 1 weight (4096 B).
    _, host = _fake_host(
        max_pinned_bytes=4096, max_pageable_bytes=4096, chunk_bytes=4096, io_buffer_bytes=4096
    )
    wid_rival = host._register(idx_rival["rival"])
    with torch.device("meta"):
        shell = nn.Linear(32, 32, bias=False)
    loader = ModelLoader(shell, idx_base, store=host, device="cpu")
    loader.set_adapters([Adapter(values={"weight": idx_val["weight"]})])
    loader.load(max_vram_bytes=None)
    torch.testing.assert_close(shell.weight, w_val)
    assert host.stats.num_pinned_entries == 1

    # Because `w_val` was cooled after materializing in VRAM, `w_rival` demotes it on Step 1!
    dst = torch.empty_like(w_rival)
    host._synchronize_ticket(
        host._transfer_batch_to_gpu((wid_rival,), (int(dst.data_ptr()),), stream=1, device=dst.device)
    )
    assert host.stats.demotions == 1
    assert host.stats.num_pageable_entries == 1
    loader.close()


def test_set_adapters_refreshes_pinned_reservation_for_loaded_offloaded_model(tmp_path: Path) -> None:
    """Adding adapters to an already-loaded offloaded model grows pinned slabs for the new weights."""
    torch.manual_seed(8407)
    ref = nn.Module()
    ref.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
    ref.requires_grad_(False)
    save_file(ref.state_dict(), tmp_path / "base4.safetensors")
    idx = SafetensorsIndex.open(tmp_path / "base4.safetensors")

    lora_a = torch.randn(32, 32, dtype=torch.float32)  # 4096 B
    lora_b = torch.randn(32, 32, dtype=torch.float32)  # 4096 B
    save_file(
        {"blocks.3.lora_A.weight": lora_a, "blocks.3.lora_B.weight": lora_b},
        tmp_path / "lora.safetensors",
    )
    lora_idx = SafetensorsIndex.open(tmp_path / "lora.safetensors")

    _, host = _fake_host(
        max_pinned_bytes=16 * 4096,
        max_pageable_bytes=0,
        chunk_bytes=4096,
        io_buffer_bytes=4096,
    )
    with torch.device("meta"):
        shell = nn.Module()
        shell.blocks = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(4)])
    loader = ModelLoader(shell, idx, store=host, device="cpu", offload_blocks=shell.blocks)
    loader.load(max_vram_bytes=loader.min_vram_bytes)
    assert host.stats.pinned_reserved_bytes == 4 * 4096

    # Attaching a 2 x 4096 B LoRA to an already-loaded offloaded model must grow reserved slabs!
    loader.set_adapters(
        [
            Adapter(
                deltas={
                    "blocks.3.lora_A.weight": lora_idx["blocks.3.lora_A.weight"],
                    "blocks.3.lora_B.weight": lora_idx["blocks.3.lora_B.weight"],
                }
            )
        ],
        [1.0],
    )
    assert host.stats.pinned_reserved_bytes == 6 * 4096
    loader.close()
