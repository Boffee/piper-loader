"""Shared scalar validators, 64B-aligned byte-buffer field views, and GPU accounting helpers."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

FIELD_ALIGNMENT = 64

ParameterTarget = tuple[nn.Module, str, bool]  # (parent_module, leaf_name, is_parameter)


def align_up(size: int, alignment: int = FIELD_ALIGNMENT) -> int:
    return (size + alignment - 1) & ~(alignment - 1)


def compute_packed_field_offsets(
    field_row_bytes: Sequence[int], num_rows: int
) -> tuple[tuple[int, ...], int]:
    """Return 64B-aligned byte offsets and total packed byte size for `num_rows` across fields."""
    offsets: list[int] = []
    cursor = 0
    for index, row_bytes in enumerate(field_row_bytes):
        offsets.append(cursor)
        end = cursor + num_rows * row_bytes
        cursor = align_up(end) if index + 1 < len(field_row_bytes) else end
    return tuple(offsets), cursor


def set_targets(targets: Sequence[ParameterTarget], value: torch.Tensor) -> None:
    """Install `value` onto every bound parameter/buffer target (preserving shared tied parameters)."""
    parameter_value: nn.Parameter | None = None
    for parent, leaf, is_parameter in targets:
        if is_parameter:
            if parameter_value is None:
                parameter_value = (
                    value
                    if isinstance(value, nn.Parameter)
                    else nn.Parameter(value, requires_grad=False)
                )
            parent._parameters[leaf] = parameter_value
        else:
            parent._buffers[leaf] = value


def require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


def require_nonnegative_int(value: object, name: str) -> int:
    parsed = require_int(value, name)
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0; got {parsed}.")
    return parsed


def require_positive_int(value: object, name: str) -> int:
    parsed = require_nonnegative_int(value, name)
    if parsed < 1:
        raise ValueError(f"{name} must be >= 1; got {parsed}.")
    return parsed


def require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {type(value).__name__}.")
    return value


def require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if min_value is not None and not (parsed >= min_value):
        raise ValueError(f"{name} must be >= {min_value}; got {value!r}.")
    return parsed


def with_error_suppressed(active: bool) -> contextlib.AbstractContextManager[object]:
    """Suppress exceptions during rollback/cleanup when an outer exception is already active."""
    return contextlib.suppress(BaseException) if active else contextlib.nullcontext()


@contextlib.contextmanager
def with_finish_scope(on_finish: Callable[[bool], object]) -> Generator[None]:
    """Run `on_finish(exception_active)` on exit, treating `GeneratorExit` as normal close."""
    exception_active = False
    try:
        yield
    except BaseException as error:
        exception_active = not isinstance(error, GeneratorExit)
        raise
    finally:
        on_finish(exception_active)


@contextlib.contextmanager
def enter_prefetch_scope[T](
    resolve: Callable[[], T],
    *,
    label: str,
    take_label: str,
    on_finish: Callable[[bool], None] | None = None,
) -> Generator[Callable[[], T]]:
    """Yield a one-shot `take_*()` callable with deterministic exit cleanup."""
    taken = False
    finished = False

    def _take() -> T:
        nonlocal taken
        if taken:
            raise RuntimeError(f"{label} result has already been taken.")
        if finished:
            raise RuntimeError(f"Cannot call {take_label} after exiting {label}.")
        taken = True
        return resolve()

    def _finish(exception_active: bool) -> None:
        nonlocal finished
        finished = True
        if on_finish is not None:
            on_finish(exception_active)

    with with_finish_scope(_finish):
        yield _take


def run_best_effort(steps: Iterable[Callable[[], object]]) -> None:
    """Execute every cleanup step, re-raising the first exception encountered."""
    first_error: BaseException | None = None
    for step in steps:
        try:
            step()
        except BaseException as error:  # noqa: BLE001 - collect first error across cleanup steps
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def run_unload(
    synchronize_steps: Iterable[Callable[[], object]],
    on_synchronized: Callable[[], object],
    *,
    after: Iterable[Callable[[], object]] = (),
) -> None:
    """Run all `synchronize_steps`; invoke `on_synchronized` only if all succeed, then run `after`."""
    first_error: BaseException | None = None
    try:
        run_best_effort(synchronize_steps)
    except BaseException as error:  # noqa: BLE001 - preserve sync failure and skip state reset
        first_error = error
    tail = (on_synchronized, *after) if first_error is None else after
    try:
        run_best_effort(tail)
    except BaseException as error:  # noqa: BLE001 - preserve earlier synchronization error
        if first_error is None:
            first_error = error
    if first_error is not None:
        raise first_error


def compute_allocated_device_bytes(tensors: Iterable[torch.Tensor | None]) -> int:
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


def synchronize_if_live_cuda(device: torch.device, probe: torch.Tensor | None) -> None:
    if (
        device.type == "cuda"
        and probe is not None
        and type(probe) is torch.Tensor
        and torch.cuda.is_available()
    ):
        torch.cuda.synchronize(device)


@dataclass(frozen=True)
class PackedField:
    """One fixed-size tensor field inside a packed `[num_slots, record_stride_bytes]` uint8 buffer."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    field_bytes: int
    offset: int


def build_strided_view(byte_buffer: torch.Tensor, field: PackedField) -> torch.Tensor:
    """Build a zero-copy `[num_slots, *field.shape]` view inside a 2-D uint8 buffer (compile-safe)."""
    num_slots, stride_bytes = int(byte_buffer.shape[0]), int(byte_buffer.shape[1])
    element_bytes = field.dtype.itemsize
    if field.offset % element_bytes != 0 or stride_bytes % element_bytes != 0:
        raise ValueError(
            f"Field {field.name!r} alignment incompatible with dtype {field.dtype} ({element_bytes}B)."
        )
    sliced = byte_buffer[:, field.offset : field.offset + field.field_bytes]
    typed = sliced if field.dtype is byte_buffer.dtype else sliced.view(field.dtype)
    return typed.view(num_slots, *field.shape)
