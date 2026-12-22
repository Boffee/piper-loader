"""Shared scalar validators, 64B-aligned byte-slab field views, and GPU accounting helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

FIELD_ALIGN = 64

ParamTarget = tuple[nn.Module, str, bool]  # (parent_module, leaf_name, is_param)


def align_up(n: int, align: int = FIELD_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def packed_field_offsets(
    field_row_bytes: Sequence[int], num_rows: int
) -> tuple[tuple[int, ...], int]:
    """Return 64B-aligned byte offsets and total packed byte size for `num_rows` across fields."""
    offs: list[int] = []
    cursor = 0
    for i, rb in enumerate(field_row_bytes):
        offs.append(cursor)
        end = cursor + num_rows * rb
        cursor = align_up(end) if i + 1 < len(field_row_bytes) else end
    return tuple(offs), cursor


def set_targets(targets: Sequence[ParamTarget], value: torch.Tensor) -> None:
    """Install `value` onto every bound parameter/buffer target (preserving shared tied params)."""
    param_val: nn.Parameter | None = None
    for parent, leaf, is_param in targets:
        if is_param:
            if param_val is None:
                param_val = (
                    value
                    if isinstance(value, nn.Parameter)
                    else nn.Parameter(value, requires_grad=False)
                )
            parent._parameters[leaf] = param_val
        else:
            parent._buffers[leaf] = value


def require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


def require_nonneg_int(value: object, name: str) -> int:
    val = require_int(value, name)
    if val < 0:
        raise ValueError(f"{name} must be >= 0; got {val}.")
    return val


def require_pos_int(value: object, name: str) -> int:
    val = require_nonneg_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be >= 1; got {val}.")
    return val


def require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    ge: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if ge is not None and not (val >= ge):
        raise ValueError(f"{name} must be >= {ge}; got {value!r}.")
    return val


def run_best_effort(steps: Iterable[Callable[[], object]]) -> None:
    """Execute every cleanup step, re-raising the first exception encountered."""
    first_err: BaseException | None = None
    for step in steps:
        try:
            step()
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def allocated_device_bytes(tensors: Iterable[torch.Tensor | None]) -> int:
    """Sum exact byte sizes of unique non-None tensors."""
    seen: set[int] = set()
    total = 0
    for tensor in tensors:
        if tensor is not None and id(tensor) not in seen:
            seen.add(id(tensor))
            total += int(tensor.nbytes)
    return total


def validate_id_tensor(ids: torch.Tensor, device: torch.device | None, name: str) -> None:
    if not isinstance(ids, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(ids).__name__}.")
    if device is not None and ids.device != device:
        raise ValueError(f"{name} must be on {device}; got {ids.device}.")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must have dtype int32 or int64; got {ids.dtype}.")


def sync_if_live_cuda(device: torch.device, probe: torch.Tensor | None) -> None:
    if (
        device.type == "cuda"
        and probe is not None
        and type(probe) is torch.Tensor
        and torch.cuda.is_available()
    ):
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class PackedField:
    """One fixed-size tensor field inside a packed `[num_slots, record_stride_bytes]` uint8 slab."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    field_bytes: int
    offset: int


def make_strided_view(slab_u8: torch.Tensor, field: PackedField) -> torch.Tensor:
    """Build a zero-copy `[num_slots, *field.shape]` view inside a 2-D uint8 slab (compile-safe)."""
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    elem_bytes = field.dtype.itemsize
    if field.offset % elem_bytes != 0 or stride_bytes % elem_bytes != 0:
        raise ValueError(
            f"Field {field.name!r} alignment incompatible with dtype {field.dtype} ({elem_bytes}B)."
        )
    return slab_u8[:, field.offset : field.offset + field.field_bytes].view(field.dtype).view(
        num_slots, *field.shape
    )
