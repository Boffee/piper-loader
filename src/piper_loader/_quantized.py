"""Format-agnostic `piper-kernels` `QuantizedWeight` storage and transcode bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._staging import register_source, unregister_entries
from .checkpoint import _MAX_CPU_VALIDATED_FIELD_BYTES, QuantizedWeightSpec
from .host_store import HostStore


@dataclass(frozen=True)
class RegisteredQuantized:
    """Registered quantized weight whose raw storage fields live in :class:`HostStore`."""

    spec: QuantizedWeightSpec
    field_names: tuple[str, ...]
    field_entry_ids: tuple[int, ...]
    field_shapes: tuple[tuple[int, ...], ...]
    field_dtypes: tuple[torch.dtype, ...]
    resolved_active_type: type[torch.Tensor]
    vram_bytes: int
    owned_memory_entry_ids: tuple[int, ...] = ()

    @property
    def needs_transcode(self) -> bool:
        return self.resolved_active_type is not self.spec.weight_type


def resolve_active_type(spec: QuantizedWeightSpec) -> type[torch.Tensor]:
    """Return the target active tensor type for `spec` (`weight_type` when `active_type` is `None`)."""
    return spec.weight_type if spec.active_type is None else spec.active_type


def build_quantized_metadata_key(
    metadata: Mapping[str, object],
) -> tuple[tuple[str, str], ...]:
    """Return a hashable, order-independent key for quantized weight metadata."""
    return tuple(sorted((key, repr(value)) for key, value in metadata.items()))


def compute_tensor_storage_bytes(tensor: torch.Tensor) -> int:
    """Return GPU/host storage byte size for a plain `Tensor` or `QuantizedWeight`."""
    if isinstance(tensor, QuantizedWeight):
        storage_map, _ = tensor.as_storage()
        return sum(int(field.numel() * field.element_size()) for field in storage_map.values())
    return int(tensor.numel() * tensor.element_size())


def build_meta_active_for_spec(spec: QuantizedWeightSpec) -> torch.Tensor:
    """Construct the zero-VRAM `meta` tensor matching `resolve_active_type(spec)`."""
    with torch.inference_mode(False):
        shell = spec.to_meta()
        target_type = resolve_active_type(spec)
        return (
            shell
            if target_type is type(shell)
            else shell.empty_active(target_type, device="meta")
        )


def _probe_active_target(
    spec: QuantizedWeightSpec, raw_bytes: int
) -> tuple[type[torch.Tensor], int]:
    """Resolve active target type and GPU storage bytes using a zero-VRAM `meta` shell when transcoding."""
    target_type = resolve_active_type(spec)
    if target_type is spec.weight_type:
        return target_type, raw_bytes
    return target_type, raw_bytes + compute_tensor_storage_bytes(build_meta_active_for_spec(spec))


def register_quantized(store: HostStore, spec: QuantizedWeightSpec) -> RegisteredQuantized:
    """Register every storage field of a :class:`QuantizedWeightSpec` in `store`."""
    names = tuple(spec.storage.keys())
    field_shapes = tuple(tuple(spec.storage[name].shape) for name in names)
    field_dtypes = tuple(spec.storage[name].dtype for name in names)
    raw_bytes = sum(
        dtype.itemsize * math.prod(shape)
        for dtype, shape in zip(field_dtypes, field_shapes, strict=True)
    )
    # Probe active target before HostStore registration so probe errors leak zero entry IDs.
    resolved_active, vram_bytes = _probe_active_target(spec, raw_bytes)
    # Build a pure-meta shell spec so RegisteredQuantized drops caller CPU field references (#62).
    with torch.inference_mode(False):
        meta_spec = QuantizedWeightSpec(
            spec.weight_type,
            {
                name: torch.empty(shape, dtype=dtype, device="meta")
                for name, shape, dtype in zip(names, field_shapes, field_dtypes, strict=True)
            },
            spec.metadata,
            active_type=spec.active_type,
        )

    entry_ids: list[int] = []
    owned_memory_entry_ids: list[int] = []
    try:
        for name in names:
            entry_ids.append(register_source(store, spec.storage[name], owned_memory_entry_ids))
    except BaseException:
        unregister_entries(store, owned_memory_entry_ids)
        raise
    return RegisteredQuantized(
        spec=meta_spec,
        field_names=names,
        field_entry_ids=tuple(entry_ids),
        field_shapes=field_shapes,
        field_dtypes=field_dtypes,
        resolved_active_type=resolved_active,
        vram_bytes=vram_bytes,
        owned_memory_entry_ids=tuple(owned_memory_entry_ids),
    )


def build_quantized_active(
    registered: RegisteredQuantized,
    raw_buffers: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Reconstruct the active quantized wrapper (or allocate its transcode target) from `raw_buffers`."""
    with torch.inference_mode(False):
        wrapper = registered.spec.weight_type.from_storage(
            raw_buffers, dict(registered.spec.metadata)
        )
        if registered.resolved_active_type is not type(wrapper):
            return wrapper.empty_active(registered.resolved_active_type, device=device)
        return wrapper


def allocate_quantized_buffers(
    registered: RegisteredQuantized,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Allocate device storage buffers and reconstruct the active quantized wrapper.

    Returns `(raw_field_buffers, active_wrapper_tensor)`. When transcoding is
    needed, `raw_field_buffers` holds the packed staging tensors and
    `active_wrapper_tensor` is the pre-allocated target produced by `empty_active()`.
    """
    with torch.inference_mode(False):
        raw_buffers = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, shape, dtype in zip(
                registered.field_names,
                registered.field_shapes,
                registered.field_dtypes,
                strict=True,
            )
        }
        return raw_buffers, build_quantized_active(registered, raw_buffers, device)


def validate_cpu_fields_if_required(store: HostStore, registered: RegisteredQuantized) -> None:
    """Validate untrusted host metadata fields (e.g., variable-row Trellis `row_offsets`)."""
    required_fields = registered.spec.weight_type.cpu_validated_slots
    if not required_fields or not any(name in required_fields for name in registered.field_names):
        return
    cpu_fields: dict[str, torch.Tensor] = {}
    for name, entry_id, shape, dtype in zip(
        registered.field_names,
        registered.field_entry_ids,
        registered.field_shapes,
        registered.field_dtypes,
        strict=True,
    ):
        if name in required_fields:
            field_bytes = math.prod(shape) * dtype.itemsize
            if field_bytes > _MAX_CPU_VALIDATED_FIELD_BYTES:
                raise ValueError(
                    f"Quantized metadata field {name!r} byte size ({field_bytes}) exceeds "
                    f"max_bytes limit ({_MAX_CPU_VALIDATED_FIELD_BYTES})."
                )
            cpu_fields[name] = store._read_cpu_tensor(entry_id, dtype=dtype, shape=shape)
    if cpu_fields:
        registered.spec._validate_cpu_fields(cpu_fields)


def transcode_staged_on_stream(
    registered: RegisteredQuantized,
    raw_buffers: Mapping[str, torch.Tensor],
    active_target: torch.Tensor,
) -> None:
    """Run `piper-kernels` GPU transcode if `registered` requires a distinct active type."""
    if not registered.needs_transcode:
        return
    staged_wrapper = registered.spec.weight_type.from_storage(
        raw_buffers, dict(registered.spec.metadata)
    )
    staged_wrapper.transcode(out=active_target)
