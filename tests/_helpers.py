"""Shared numpy-free test helpers, skip markers, and quantized test-data builders."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from piper_loader import GpuRuntime, WeightStore, QuantizedSpec
from piper_loader.weight_store import _tensor_to_bytes as tensor_to_bytes

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required")
MULTI_GPU = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="At least 2 CUDA/ROCm GPUs required"
)

_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}


def save_file(
    tensors: Mapping[str, torch.Tensor],
    path: Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Minimal numpy-free `.safetensors` writer matching `safetensors.torch.save_file`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        contig = t.detach().cpu().contiguous()
        raw = tensor_to_bytes(contig)
        header[name] = {
            "dtype": _ST_DTYPE[contig.dtype],
            "shape": list(contig.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def make_fake_host(
    *,
    max_pinned_bytes: int = 32 * 1024 * 1024,
    max_pageable_bytes: int = 32 * 1024 * 1024,
    chunk_bytes: int = 64 * 1024,
    num_io_buffers: int = 2,
    io_buffer_bytes: int = 64 * 1024,
) -> tuple[GpuRuntime, WeightStore]:
    """Create a deterministic CPU `FakeGpuRuntime` + `WeightStore` stack."""
    rt = GpuRuntime.fake()
    host = WeightStore(
        rt,
        max_pinned_bytes=max_pinned_bytes,
        max_pageable_bytes=max_pageable_bytes,
        chunk_bytes=chunk_bytes,
        num_io_buffers=num_io_buffers,
        io_buffer_bytes=io_buffer_bytes,
    )
    return rt, host


def transfer_one(
    host: WeightStore,
    wid: int,
    dst: torch.Tensor,
    *,
    stream: int,
    cache_in_ram: bool = True,
) -> int:
    """Transfer a single registered weight into `dst` via WeightStore's internal batch API."""
    return host._transfer_batch_to_gpu(
        (wid,),
        (int(dst.data_ptr()),),
        stream=stream,
        device=dst.device,
        cache_in_ram=cache_in_ram,
    )


def make_varrow_trellis(
    rows: int = 32,
    cols: int = 1024,
    *,
    block_size: int = 256,
    group_size: int = 64,
    seed: int = 2,
) -> ConvRotTrellisTensor:
    """Construct a 2-D variable-row `ConvRotTrellisTensor` mixing 2/3/4-bpw rows."""
    gen = torch.Generator().manual_seed(seed)
    blocks_per_row = cols // block_size
    pattern = [64, 96, 128]
    widths = torch.tensor(
        [pattern[i % len(pattern)] for i in range(rows)], dtype=torch.int32
    )
    row_offsets = torch.zeros(rows + 1, dtype=torch.int32)
    row_offsets[1:] = torch.cumsum(widths, dim=0)
    total_bytes = int(row_offsets[-1].item()) * blocks_per_row
    return ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.randint(0, 256, (total_bytes,), dtype=torch.uint8, generator=gen),
            "block_scales": torch.randint(
                1, 200, (rows, blocks_per_row), dtype=torch.uint8, generator=gen
            ),
            "scale": torch.rand((rows, 1), dtype=torch.float32, generator=gen) + 0.1,
            "row_offsets": row_offsets,
        },
        {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
    )


def make_int8_experts(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    group_size: int = 64,
    activation_fn: str = "swiglu",
    seed: int = 19,
) -> tuple[ConvRotInt8Tensor, ConvRotInt8Tensor, list[dict[str, ConvRotInt8Tensor]]]:
    """Construct 3-D reference `ConvRotInt8Tensor` pair + per-expert 2-D dicts."""
    gen = torch.Generator().manual_seed(seed)
    gate_up_out = intermediate_size if activation_fn == "gelu_tanh" else 2 * intermediate_size
    gu_hp = torch.randn((num_experts, gate_up_out, hidden_size), dtype=torch.bfloat16, generator=gen)
    dn_hp = torch.randn((num_experts, hidden_size, intermediate_size), dtype=torch.bfloat16, generator=gen)
    ref_gu = ConvRotInt8Tensor.from_hp(gu_hp, group_size=group_size)
    ref_dn = ConvRotInt8Tensor.from_hp(dn_hp, group_size=group_size)
    meta = {"group_size": group_size, "dtype": torch.bfloat16}
    experts = [
        {
            "gate_up": ConvRotInt8Tensor.from_storage(
                {"qdata": ref_gu.qdata[e], "scale": ref_gu.scale[e]}, meta
            ),
            "down": ConvRotInt8Tensor.from_storage(
                {"qdata": ref_dn.qdata[e], "scale": ref_dn.scale[e]}, meta
            ),
        }
        for e in range(num_experts)
    ]
    return ref_gu, ref_dn, experts


def make_custom_varrow_trellis_experts(
    gu_row_widths: list[torch.Tensor],
    dn_row_widths: list[torch.Tensor],
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    group_size: int = 64,
    seed: int = 101,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct 3-D reference + per-expert `QuantizedSpec` dicts from explicit row widths."""
    assert len(gu_row_widths) == len(dn_row_widths)
    num_experts = len(gu_row_widths)
    gen = torch.Generator().manual_seed(seed)
    meta = {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16}

    def _proj(
        widths_list: list[torch.Tensor], out_f: int, blocks: int
    ) -> tuple[ConvRotTrellisTensor, list[QuantizedSpec]]:
        q_list: list[torch.Tensor] = []
        row_offs = torch.zeros((num_experts, out_f + 1), dtype=torch.int32)
        slot_offs: list[int] = []
        cursor = 0
        for e, w in enumerate(widths_list):
            assert w.shape == (out_f,)
            row_offs[e, 1:] = torch.cumsum(w.to(torch.int32), dim=0)
            nbytes = int(row_offs[e, -1].item()) * blocks
            q_list.append(torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen))
            slot_offs.append(cursor)
            cursor += nbytes
        q1d = torch.cat(q_list)
        bscales = torch.randint(1, 200, (num_experts, out_f, blocks), dtype=torch.uint8, generator=gen)
        scales = torch.rand((num_experts, out_f, 1), dtype=torch.float32, generator=gen) + 0.1
        ref = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": q1d,
                "block_scales": bscales,
                "scale": scales,
                "row_offsets": row_offs,
                "slot_offsets": torch.tensor(slot_offs, dtype=torch.int64),
            },
            meta,
        )
        per_expert = [
            QuantizedSpec(
                wrapper_type=ConvRotTrellisTensor,
                storage={
                    "bitstreams": q_list[e],
                    "block_scales": bscales[e],
                    "scale": scales[e],
                    "row_offsets": row_offs[e],
                },
                metadata=meta,
            )
            for e in range(num_experts)
        ]
        return ref, per_expert

    ref_gu, per_gu = _proj(gu_row_widths, 2 * intermediate_size, hidden_size // block_size)
    ref_dn, per_dn = _proj(dn_row_widths, hidden_size, intermediate_size // block_size)
    experts = [{"gate_up": per_gu[e], "down": per_dn[e]} for e in range(num_experts)]
    return ref_gu, ref_dn, experts


def make_varrow_trellis_experts(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    group_size: int = 64,
    widths_pattern: tuple[int, ...] = (64, 96, 128),
    mixed_per_expert: bool = False,
    seed: int = 17,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, QuantizedSpec]]]:
    """Construct 3-D variable-row `ConvRotTrellisTensor` pair + per-expert `QuantizedSpec` dicts."""

    def _widths(out_f: int) -> list[torch.Tensor]:
        return [
            torch.full((out_f,), widths_pattern[e % 2], dtype=torch.int32)
            if mixed_per_expert
            else torch.tensor(
                [widths_pattern[(r + e) % len(widths_pattern)] for r in range(out_f)],
                dtype=torch.int32,
            )
            for e in range(num_experts)
        ]

    return make_custom_varrow_trellis_experts(
        _widths(2 * intermediate_size),
        _widths(hidden_size),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_size=block_size,
        group_size=group_size,
        seed=seed,
    )


def make_uniform_trellis(
    rows: int = 32,
    cols: int = 1024,
    *,
    block_size: int = 256,
    group_size: int = 64,
    bytes_per_block: int = 112,
    seed: int = 3,
) -> ConvRotTrellisTensor:
    """Construct a 2-D uniform `ConvRotTrellisTensor` without `row_offsets`."""
    gen = torch.Generator().manual_seed(seed)
    blocks_per_row = cols // block_size
    row_bytes = blocks_per_row * bytes_per_block
    return ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": torch.randint(0, 256, (rows, row_bytes), dtype=torch.uint8, generator=gen),
            "block_scales": torch.randint(
                1, 64, (rows, blocks_per_row), dtype=torch.uint8, generator=gen
            ),
            "scale": torch.rand((rows, 1), dtype=torch.float32, generator=gen) + 0.1,
        },
        {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16},
    )


def make_uniform_trellis_experts(
    num_experts: int,
    *,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    block_size: int = 256,
    group_size: int = 64,
    bytes_per_block: int = 112,
    seed: int = 29,
) -> tuple[ConvRotTrellisTensor, ConvRotTrellisTensor, list[dict[str, ConvRotTrellisTensor]]]:
    """Construct 3-D uniform `ConvRotTrellisTensor` reference pair + per-expert 2-D uniform dicts."""
    gen = torch.Generator().manual_seed(seed)
    meta = {"block_size": block_size, "group_size": group_size, "dtype": torch.bfloat16}

    def _proj(out_f: int, in_f: int) -> tuple[ConvRotTrellisTensor, list[ConvRotTrellisTensor]]:
        blocks = in_f // block_size
        row_bytes = blocks * bytes_per_block
        bs = torch.randint(0, 256, (num_experts, out_f, row_bytes), dtype=torch.uint8, generator=gen)
        bscales = torch.randint(1, 64, (num_experts, out_f, blocks), dtype=torch.uint8, generator=gen)
        scales = torch.rand((num_experts, out_f, 1), dtype=torch.float32, generator=gen) + 0.1
        ref = ConvRotTrellisTensor.from_storage(
            {"bitstreams": bs, "block_scales": bscales, "scale": scales}, meta
        )
        per_expert = [
            ConvRotTrellisTensor.from_storage(
                {"bitstreams": bs[e], "block_scales": bscales[e], "scale": scales[e]}, meta
            )
            for e in range(num_experts)
        ]
        return ref, per_expert

    ref_gu, per_gu = _proj(2 * intermediate_size, hidden_size)
    ref_dn, per_dn = _proj(hidden_size, intermediate_size)
    experts = [{"gate_up": per_gu[e], "down": per_dn[e]} for e in range(num_experts)]
    return ref_gu, ref_dn, experts
