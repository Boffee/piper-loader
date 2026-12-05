"""Format-agnostic `piper-kernels` `QuantizedWeight` storage and transcode bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from .checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES, FileSlice, QuantizedSpec, WeightSource
from .host_store import HostStore, TicketRing


@dataclass(frozen=True, slots=True)
class RegisteredQuantized:
    """Registered quantized weight whose raw storage slots live in :class:`HostStore`."""

    spec: QuantizedSpec
    slot_names: tuple[str, ...]
    slot_weight_ids: tuple[int, ...]
    slot_shapes: tuple[tuple[int, ...], ...]
    slot_dtypes: tuple[torch.dtype, ...]
    resolved_active_type: type[Any]
    gpu_bytes: int

    @property
    def total_storage_bytes(self) -> int:
        return sum(
            int(torch.empty(0, dtype=dt).element_size()) * math.prod(sh)
            for dt, sh in zip(self.slot_dtypes, self.slot_shapes, strict=True)
        )


def _source_meta(src: WeightSource) -> tuple[tuple[int, ...], torch.dtype]:
    if isinstance(src, FileSlice):
        return src.shape, src.dtype
    return tuple(src.shape), src.dtype


def _probe_active_target(
    spec: QuantizedSpec,
    slot_names: tuple[str, ...],
    slot_shapes: tuple[tuple[int, ...], ...],
    slot_dtypes: tuple[torch.dtype, ...],
    raw_bytes: int,
) -> tuple[type[Any], int]:
    """Resolve true active type and GPU slot bytes using a zero-VRAM `meta` shell.

    Handles formats whose `default_active_type` is an instance `@property` on
    `QuantizedWeight` rather than a class attribute.
    """
    if spec.active_type is spec.wrapper_type:
        return spec.wrapper_type, raw_bytes
    try:
        meta_bufs = {
            name: torch.empty(shape, dtype=dtype, device="meta")
            for name, shape, dtype in zip(slot_names, slot_shapes, slot_dtypes, strict=True)
        }
        shell = spec.wrapper_type.from_storage(meta_bufs, dict(spec.metadata))
        target_type = _resolve_target_type(spec, shell)
        if target_type is type(shell):
            return target_type, raw_bytes
        active = shell.empty_active(target_type, device="meta")
        if hasattr(active, "as_storage"):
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
        sh, dt = _source_meta(src)
        wid = host.register_cached(src) if isinstance(src, FileSlice) else host.register(src)
        wids.append(wid)
        shapes.append(sh)
        dtypes.append(dt)
    shapes_t = tuple(shapes)
    dtypes_t = tuple(dtypes)
    raw_bytes = sum(
        int(torch.empty(0, dtype=dt).element_size()) * math.prod(sh)
        for dt, sh in zip(dtypes_t, shapes_t, strict=True)
    )
    resolved_active, gpu_bytes = _probe_active_target(spec, names, shapes_t, dtypes_t, raw_bytes)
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
    active_type: type[Any] | None = None,
) -> RegisteredQuantized:
    """Register an in-memory `piper_kernels.weights.QuantizedWeight` instance in `host`."""
    storage_map, metadata = getattr(weight, "as_storage")()  # noqa: B009
    spec = QuantizedSpec(
        wrapper_type=type(weight),
        storage=storage_map,
        metadata=metadata,
        active_type=active_type,
    )
    return register_quantized(host, spec)


def _resolve_target_type(spec: QuantizedSpec, wrapper: torch.Tensor) -> type[Any]:
    return (
        spec.active_type
        or getattr(wrapper, "default_active_type", None)
        or type(wrapper)
    )


def estimate_quantized_gpu_bytes(reg: RegisteredQuantized) -> int:
    """Return total GPU bytes needed for one slot of `reg` without allocating GPU VRAM."""
    return reg.gpu_bytes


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


def _freeze_meta_value(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze_meta_value(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_meta_value(v) for v in value)
    return value


def _validation_cache_key(
    reg: RegisteredQuantized,
) -> tuple[tuple[int, ...], tuple[object, ...]] | None:
    try:
        frozen_meta = tuple(
            sorted((str(k), _freeze_meta_value(v)) for k, v in reg.spec.metadata.items())
        )
        key = (
            reg.slot_weight_ids,
            (
                reg.spec.wrapper_type,
                reg.slot_names,
                reg.slot_shapes,
                reg.slot_dtypes,
                frozen_meta,
            ),
        )
        hash(key)
    except TypeError:
        return None
    return key


def validate_cpu_slots_if_required(host: HostStore, reg: RegisteredQuantized) -> None:
    """Validate untrusted host metadata slots once per registered weight (e.g. Trellis `row_offsets`)."""
    req_slots: tuple[str, ...] = getattr(reg.spec.wrapper_type, "cpu_validated_slots", ())
    if not req_slots or not any(name in req_slots for name in reg.slot_names):
        return
    cache_key = _validation_cache_key(reg)
    if cache_key is not None and host._is_cpu_slots_validated(cache_key):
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
        # Build lightweight all-`meta` shell (all storage slots must share one device)
        # and pass materialized host tensors to `validate_cpu_slots(cpu_slots)`.
        with torch.inference_mode(False):
            meta_slots: Mapping[str, torch.Tensor] = {
                name: torch.empty(shape, dtype=dtype, device="meta")
                for name, shape, dtype in zip(
                    reg.slot_names, reg.slot_shapes, reg.slot_dtypes, strict=True
                )
            }
            shell = reg.spec.wrapper_type.from_storage(meta_slots, dict(reg.spec.metadata))
        shell.validate_cpu_slots(cpu_slots)
    if cache_key is not None:
        host._mark_cpu_slots_validated(cache_key)


def transcode_staged_on_stream(
    reg: RegisteredQuantized,
    raw_bufs: Mapping[str, torch.Tensor],
    active_target: torch.Tensor,
    *,
    host: HostStore,
    tickets: TicketRing,
    stream: int,
) -> None:
    """Validate required CPU metadata slots once and run `piper-kernels` GPU transcode if needed."""
    del tickets, stream
    validate_cpu_slots_if_required(host, reg)
    staged_wrapper = reg.spec.wrapper_type.from_storage(raw_bufs, dict(reg.spec.metadata))
    if _resolve_target_type(reg.spec, staged_wrapper) is type(staged_wrapper):
        return
    staged_wrapper.transcode_into(active_target)
