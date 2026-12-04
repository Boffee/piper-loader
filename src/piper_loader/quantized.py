"""Format-agnostic `piper-kernels` `QuantizedWeight` storage and transcode bridge."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from .checkpoint import FileSlice, QuantizedSpec, WeightSource
from .host_store import HostStore, TicketRing


@dataclass(frozen=True, slots=True)
class RegisteredQuantized:
    """Registered quantized weight whose raw storage slots live in :class:`HostStore`."""

    spec: QuantizedSpec
    slot_names: tuple[str, ...]
    slot_weight_ids: tuple[int, ...]
    slot_shapes: tuple[tuple[int, ...], ...]
    slot_dtypes: tuple[torch.dtype, ...]

    @property
    def total_storage_bytes(self) -> int:
        return sum(
            int(torch.empty(0, dtype=dt).element_size()) * _prod(sh)
            for dt, sh in zip(self.slot_dtypes, self.slot_shapes, strict=True)
        )


def _prod(shape: tuple[int, ...]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def _source_meta(src: WeightSource) -> tuple[tuple[int, ...], torch.dtype]:
    if isinstance(src, FileSlice):
        return src.shape, src.dtype
    return tuple(src.shape), src.dtype


def register_quantized(host: HostStore, spec: QuantizedSpec) -> RegisteredQuantized:
    """Register every storage slot of a :class:`QuantizedSpec` in `host`."""
    names = tuple(spec.storage.keys())
    wids: list[int] = []
    shapes: list[tuple[int, ...]] = []
    dtypes: list[torch.dtype] = []
    for name in names:
        src = spec.storage[name]
        sh, dt = _source_meta(src)
        wids.append(host.register(src))
        shapes.append(sh)
        dtypes.append(dt)
    return RegisteredQuantized(
        spec=spec,
        slot_names=names,
        slot_weight_ids=tuple(wids),
        slot_shapes=tuple(shapes),
        slot_dtypes=tuple(dtypes),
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
    if not req_slots:
        return
    cpu_slots: dict[str, torch.Tensor] = {}
    for name, wid, shape, dtype in zip(
        reg.slot_names, reg.slot_weight_ids, reg.slot_shapes, reg.slot_dtypes, strict=True
    ):
        if name in req_slots:
            cpu_slots[name] = host.read_cpu_tensor(wid, dtype=dtype, shape=shape)
    if cpu_slots:
        # Build lightweight meta/cpu shell for validation via the wrapper contract.
        meta_slots: Mapping[str, torch.Tensor] = {
            name: cpu_slots.get(name, torch.empty(shape, dtype=dtype, device="meta"))
            for name, shape, dtype in zip(
                reg.slot_names, reg.slot_shapes, reg.slot_dtypes, strict=True
            )
        }
        shell = reg.spec.wrapper_type.from_storage(meta_slots, dict(reg.spec.metadata))
        shell.validate_cpu_slots(cpu_slots)


def transcode_staged_on_stream(
    reg: RegisteredQuantized,
    raw_bufs: Mapping[str, torch.Tensor],
    active_target: torch.Tensor,
    *,
    host: HostStore,
    tickets: TicketRing,
    stream: int,
) -> None:
    """Run `piper-kernels` GPU transcode (`transcode_into`) on the active copy stream."""
    del tickets, stream
    staged_wrapper = reg.spec.wrapper_type.from_storage(raw_bufs, dict(reg.spec.metadata))
    if _resolve_target_type(reg.spec, staged_wrapper) is type(staged_wrapper):
        return
    validate_cpu_slots_if_required(host, reg)
    staged_wrapper.transcode_into(active_target)
