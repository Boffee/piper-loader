"""Format-agnostic `piper-kernels` `QuantizedWeight` storage and transcode bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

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
    owned_mem_weight_ids: tuple[int, ...] = ()


def tensor_storage_bytes(tensor: torch.Tensor) -> int:
    """Return GPU/host storage byte size for a plain `Tensor` or `QuantizedWeight`."""
    if isinstance(tensor, QuantizedWeight):
        storage_map, _ = tensor.as_storage()
        return sum(int(t.numel() * t.element_size()) for t in storage_map.values())
    return int(tensor.numel() * tensor.element_size())


def meta_active_for_spec(spec: QuantizedSpec) -> torch.Tensor:
    """Construct the zero-VRAM `meta` tensor matching `spec.resolved_active_type`."""
    with torch.inference_mode(False):
        shell = spec.to_meta()
        target_type = spec.resolved_active_type
        return shell if target_type is type(shell) else shell.empty_active(target_type, device="meta")


def _probe_active_target(spec: QuantizedSpec, raw_bytes: int) -> tuple[type[torch.Tensor], int]:
    """Resolve active target type and GPU slot bytes using a zero-VRAM `meta` shell when transcoding."""
    target_type = spec.resolved_active_type
    if target_type is spec.wrapper_type:
        return target_type, raw_bytes
    try:
        return target_type, raw_bytes + tensor_storage_bytes(meta_active_for_spec(spec))
    except (NotImplementedError, RuntimeError, TypeError, ValueError):
        return target_type, raw_bytes


def register_quantized(host: HostStore, spec: QuantizedSpec) -> RegisteredQuantized:
    """Register every storage slot of a :class:`QuantizedSpec` in `host`."""
    names = tuple(spec.storage.keys())
    shapes_t = tuple(tuple(spec.storage[name].shape) for name in names)
    dtypes_t = tuple(spec.storage[name].dtype for name in names)
    raw_bytes = sum(
        dt.itemsize * math.prod(sh) for dt, sh in zip(dtypes_t, shapes_t, strict=True)
    )
    # Probe active target before HostStore registration so probe errors leak zero weight IDs.
    resolved_active, gpu_bytes = _probe_active_target(spec, raw_bytes)
    # Build a pure-meta shell spec so RegisteredQuantized drops caller CPU slot references (#62).
    with torch.inference_mode(False):
        meta_spec = QuantizedSpec(
            spec.wrapper_type,
            {
                name: torch.empty(shape, dtype=dtype, device="meta")
                for name, shape, dtype in zip(names, shapes_t, dtypes_t, strict=True)
            },
            spec.metadata,
            active_type=spec.active_type,
        )

    wids: list[int] = []
    owned_mem_wids: list[int] = []
    try:
        for name in names:
            src = spec.storage[name]
            if isinstance(src, FileSlice):
                wid = host.register_cached(src)
            else:
                wid = host.register(src)
                owned_mem_wids.append(wid)
            wids.append(wid)
    except BaseException:
        for wid in owned_mem_wids:
            host.unregister(wid)
        raise
    return RegisteredQuantized(
        spec=meta_spec,
        slot_names=names,
        slot_weight_ids=tuple(wids),
        slot_shapes=shapes_t,
        slot_dtypes=dtypes_t,
        resolved_active_type=resolved_active,
        gpu_bytes=gpu_bytes,
        owned_mem_weight_ids=tuple(owned_mem_wids),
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
        target_type = reg.spec.resolved_active_type
        if target_type is not type(wrapper):
            return raw_bufs, wrapper.empty_active(target_type, device=device)
        return raw_bufs, wrapper


def validate_cpu_slots_if_required(host: HostStore, reg: RegisteredQuantized) -> None:
    """Validate untrusted host metadata slots (e.g., variable-row Trellis `row_offsets`)."""
    req_slots = reg.spec.wrapper_type.cpu_validated_slots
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
    validate_cpu: bool = True,
) -> None:
    """Validate required CPU metadata slots and run `piper-kernels` GPU transcode if needed."""
    if validate_cpu:
        validate_cpu_slots_if_required(host, reg)
    if not reg.spec.needs_transcode:
        return
    staged_wrapper = reg.spec.wrapper_type.from_storage(raw_bufs, dict(reg.spec.metadata))
    staged_wrapper.transcode_into(active_target)
