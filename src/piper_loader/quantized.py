"""Format-agnostic `piper-kernels` `QuantizedWeight` storage and transcode bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from piper_kernels.weights import QuantizedWeight

from .checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES, FileSlice, QuantizedSpec
from .host_store import HostStore


@dataclass(frozen=True, slots=True)
class RegisteredQuantized:
    """Registered quantized weight whose raw storage slots live in :class:`HostStore`."""

    spec: QuantizedSpec
    slot_names: tuple[str, ...]
    slot_weight_ids: tuple[int, ...]
    slot_shapes: tuple[tuple[int, ...], ...]
    slot_dtypes: tuple[torch.dtype, ...]
    resolved_active_type: type[torch.Tensor]
    gpu_bytes: int

    @property
    def total_storage_bytes(self) -> int:
        return sum(
            dt.itemsize * math.prod(sh)
            for dt, sh in zip(self.slot_dtypes, self.slot_shapes, strict=True)
        )


def _probe_active_target(spec: QuantizedSpec, raw_bytes: int) -> tuple[type[torch.Tensor], int]:
    """Resolve true active type and GPU slot bytes using a zero-VRAM `meta` shell."""
    if spec.active_type is spec.wrapper_type:
        return spec.wrapper_type, raw_bytes
    try:
        shell = spec._build_meta_shell()
        target_type = _resolve_target_type(spec, shell)
        if target_type is type(shell):
            return target_type, raw_bytes
        with torch.inference_mode(False):
            active = shell.empty_active(target_type, device="meta")
        if isinstance(active, QuantizedWeight):
            storage_map, _ = active.as_storage()
            active_bytes = sum(int(t.numel() * t.element_size()) for t in storage_map.values())
        elif hasattr(active, "as_storage"):
            storage_map, _ = getattr(active, "as_storage")()  # noqa: B009
            active_bytes = sum(int(t.numel() * t.element_size()) for t in storage_map.values())
        else:
            active_bytes = int(active.numel() * active.element_size())
        return target_type, raw_bytes + active_bytes
    except (NotImplementedError, RuntimeError, TypeError, ValueError):
        return spec.resolved_active_type, raw_bytes


def register_quantized(host: HostStore, spec: QuantizedSpec) -> RegisteredQuantized:
    """Register every storage slot of a :class:`QuantizedSpec` in `host`."""
    names = tuple(spec.storage.keys())
    wids: list[int] = []
    shapes: list[tuple[int, ...]] = []
    dtypes: list[torch.dtype] = []
    for name in names:
        src = spec.storage[name]
        wid = host.register_cached(src) if isinstance(src, FileSlice) else host.register(src)
        wids.append(wid)
        shapes.append(tuple(src.shape))
        dtypes.append(src.dtype)
    shapes_t = tuple(shapes)
    dtypes_t = tuple(dtypes)
    raw_bytes = sum(
        dt.itemsize * math.prod(sh) for dt, sh in zip(dtypes_t, shapes_t, strict=True)
    )
    resolved_active, gpu_bytes = _probe_active_target(spec, raw_bytes)
    return RegisteredQuantized(
        spec=spec,
        slot_names=names,
        slot_weight_ids=tuple(wids),
        slot_shapes=shapes_t,
        slot_dtypes=dtypes_t,
        resolved_active_type=resolved_active,
        gpu_bytes=gpu_bytes,
    )


def register_quantized_tensor(
    host: HostStore,
    weight: torch.Tensor,
    *,
    active_type: type[torch.Tensor] | None = None,
) -> RegisteredQuantized:
    """Register an in-memory `piper_kernels.weights.QuantizedWeight` instance in `host`."""
    storage_map, metadata = (
        weight.as_storage()
        if isinstance(weight, QuantizedWeight)
        else getattr(weight, "as_storage")()  # noqa: B009
    )
    spec = QuantizedSpec(
        wrapper_type=cast(type[QuantizedWeight], type(weight)),
        storage=storage_map,
        metadata=metadata,
        active_type=active_type,
    )
    return register_quantized(host, spec)


def _resolve_target_type(spec: QuantizedSpec, wrapper: torch.Tensor) -> type[torch.Tensor]:
    if spec.active_type is not None:
        return spec.active_type
    default_active = getattr(wrapper, "default_active_type", None)
    if isinstance(default_active, type) and issubclass(default_active, torch.Tensor):
        return default_active
    return type(wrapper)


def allocate_quantized_buffers(
    reg: RegisteredQuantized,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Allocate device storage buffers and reconstruct the active quantized wrapper.

    Returns `(raw_slot_buffers, active_wrapper_tensor)`. When transcoding is
    needed, `raw_slot_buffers` holds the packed staging tensors and
    `active_wrapper_tensor` is the pre-allocated target produced by `empty_active()`.
    """
    with torch.inference_mode(False):
        raw_bufs = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, shape, dtype in zip(
                reg.slot_names, reg.slot_shapes, reg.slot_dtypes, strict=True
            )
        }
        wrapper = reg.spec.wrapper_type.from_storage(raw_bufs, dict(reg.spec.metadata))
        target_type = _resolve_target_type(reg.spec, wrapper)
        if target_type is not type(wrapper):
            active = wrapper.empty_active(target_type, device=device)
            return raw_bufs, active
        return raw_bufs, wrapper


def validate_cpu_slots_if_required(host: HostStore, reg: RegisteredQuantized) -> None:
    """Validate untrusted host metadata slots (e.g., variable-row Trellis `row_offsets`)."""
    req_slots: tuple[str, ...] = getattr(reg.spec.wrapper_type, "cpu_validated_slots", ())
    if not req_slots or not any(name in req_slots for name in reg.slot_names):
        return
    cpu_slots: dict[str, torch.Tensor] = {}
    for name, wid, shape, dtype in zip(
        reg.slot_names, reg.slot_weight_ids, reg.slot_shapes, reg.slot_dtypes, strict=True
    ):
        if name in req_slots:
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
                raise ValueError(
                    f"Quantized metadata slot {name!r} byte size ({nbytes}) exceeds "
                    f"max_bytes limit ({MAX_CPU_VALIDATED_SLOT_BYTES})."
                )
            cpu_slots[name] = host.read_cpu_tensor(wid, dtype=dtype, shape=shape)
    if cpu_slots:
        reg.spec._validate_cpu_slots(cpu_slots)


def transcode_staged_on_stream(
    reg: RegisteredQuantized,
    raw_bufs: Mapping[str, torch.Tensor],
    active_target: torch.Tensor,
    *,
    host: HostStore,
) -> None:
    """Validate required CPU metadata slots and run `piper-kernels` GPU transcode if needed."""
    validate_cpu_slots_if_required(host, reg)
    staged_wrapper = reg.spec.wrapper_type.from_storage(raw_bufs, dict(reg.spec.metadata))
    if _resolve_target_type(reg.spec, staged_wrapper) is type(staged_wrapper):
        return
    staged_wrapper.transcode_into(active_target)
