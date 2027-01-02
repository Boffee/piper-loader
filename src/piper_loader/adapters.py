"""Declarative host adapters, online planning, staging allocation, and pure-PyTorch GPU merge."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._packing import require_bool, require_finite_float
from ._quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    build_quantized_metadata_key,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_fields_if_required,
)
from ._staging import register_source, unregister_entries
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec, WeightSource
from .host_store import HostStore

AdapterStrength = float | Mapping[str, float]

_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_ALPHA_SUFFIX = ".alpha"
_LORA_SUFFIXES = (_LORA_A_SUFFIX, _LORA_B_SUFFIX, _ALPHA_SUFFIX)
_MAX_SCALAR_BYTES = 8
_SCALABLE_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)


@dataclass(frozen=True)
class _LoRAPair:
    lora_a: WeightSource
    lora_b: WeightSource
    scale: float


@dataclass(frozen=True)
class _TargetContribution:
    lora: _LoRAPair | None = None
    delta: WeightSource | None = None
    value: CheckpointValue | None = None


def resolve_path_strength(parameter_name: str, strength: AdapterStrength) -> float:
    """Resolve effective strength for `parameter_name` via longest `.`-segment prefix match."""
    if not isinstance(strength, Mapping):
        return require_finite_float(strength, "Adapter strength")
    best_length, best_value = -1, 0.0
    for prefix, raw_value in strength.items():
        if prefix and any(not seg or seg.strip() != seg for seg in prefix.split(".")):
            raise ValueError(f"Invalid adapter strength path: {prefix!r}")
        parsed = require_finite_float(raw_value, "Adapter strength")
        if prefix == "":
            if best_length < 0:
                best_length, best_value = 0, parsed
        elif (parameter_name == prefix or parameter_name.startswith(prefix + ".")) and len(prefix) > best_length:
            best_length, best_value = len(prefix), parsed
    return best_value


def _read_scalar_float(source: WeightSource) -> float:
    shape = tuple(source.shape)
    if math.prod(shape) != 1:
        raise ValueError(f"LoRA .alpha must be a 1-element scalar; got shape {shape}.")
    tensor = source.read_cpu(max_bytes=_MAX_SCALAR_BYTES) if isinstance(source, FileTensor) else source
    value = float(tensor.item())
    if not math.isfinite(value):
        raise ValueError(f"LoRA .alpha must be finite; got {value!r}.")
    return value


def _parse_deltas(
    deltas: Mapping[str, WeightSource] | None,
) -> tuple[dict[str, WeightSource], dict[str, WeightSource], dict[str, WeightSource], dict[str, WeightSource]]:
    lora_a_map: dict[str, WeightSource] = {}
    lora_b_map: dict[str, WeightSource] = {}
    alpha_map: dict[str, WeightSource] = {}
    delta_map: dict[str, WeightSource] = {}
    if deltas is None:
        return lora_a_map, lora_b_map, alpha_map, delta_map
    if not isinstance(deltas, Mapping):
        raise TypeError(f"deltas must be a Mapping or None; got {type(deltas).__name__}.")
    for key, value in deltas.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Adapter delta keys must be non-empty strings; got {key!r}.")
        if isinstance(value, (QuantizedWeightSpec, QuantizedWeight)):
            raise ValueError(f"Additive adapter entry {key!r} cannot be quantized; pass quantized weights via values=.")
        if not isinstance(value, (FileTensor, torch.Tensor)):
            raise TypeError(f"Adapter delta {key!r} must be a Tensor or FileTensor; got {type(value).__name__}.")
        if key.endswith(_LORA_A_SUFFIX):
            lora_a_map[key[: -len(_LORA_A_SUFFIX)] + ".weight"] = value
        elif key.endswith(_LORA_B_SUFFIX):
            lora_b_map[key[: -len(_LORA_B_SUFFIX)] + ".weight"] = value
        elif key.endswith(_ALPHA_SUFFIX):
            alpha_map[key[: -len(_ALPHA_SUFFIX)] + ".weight"] = value
        else:
            delta_map[key] = value
    return lora_a_map, lora_b_map, alpha_map, delta_map


def _parse_values(
    values: Mapping[str, CheckpointValue] | None, delta_map: Mapping[str, WeightSource]
) -> dict[str, CheckpointValue]:
    value_map: dict[str, CheckpointValue] = {}
    if values is None:
        return value_map
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a Mapping or None; got {type(values).__name__}.")
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Adapter value keys must be non-empty strings; got {key!r}.")
        if key.endswith(_LORA_SUFFIXES):
            raise ValueError(f"Adapter value key {key!r} cannot use a LoRA suffix; pass LoRA entries via deltas=.")
        if key in delta_map:
            raise ValueError(f"Adapter target {key!r} cannot appear in both deltas and values.")
        if isinstance(value, QuantizedWeight):
            value_map[key] = QuantizedWeightSpec.from_weight(value)
        elif isinstance(value, (FileTensor, QuantizedWeightSpec, torch.Tensor)):
            value_map[key] = value
        else:
            raise TypeError(
                f"Adapter value {key!r} must be a Tensor, FileTensor, or QuantizedWeightSpec; "
                f"got {type(value).__name__}."
            )
    return value_map


class Adapter:
    """Immutable reusable host adapter (LoRA pairs, full-rank deltas, and complete parameter values)."""

    _targets: dict[str, _TargetContribution]
    allow_partial_targets: bool
    name: str

    def __init__(
        self,
        deltas: Mapping[str, WeightSource] | None = None,
        *,
        values: Mapping[str, CheckpointValue] | None = None,
        allow_partial_targets: bool = False,
        name: str = "",
    ) -> None:
        """Parse and validate additive `deltas` and complete-value `values` without reading file payloads."""
        require_bool(allow_partial_targets, "allow_partial_targets")
        if not isinstance(name, str):
            raise TypeError(f"name must be a str; got {type(name).__name__}.")
        lora_a_map, lora_b_map, alpha_map, delta_map = _parse_deltas(deltas)
        value_map = _parse_values(values, delta_map)

        all_lora = set(lora_a_map) | set(lora_b_map) | set(alpha_map)
        targets: dict[str, _TargetContribution] = {}
        for target_name in sorted(all_lora | set(delta_map) | set(value_map)):
            lora_pair: _LoRAPair | None = None
            if target_name in all_lora:
                lora_a, lora_b = lora_a_map.get(target_name), lora_b_map.get(target_name)
                if lora_a is None or lora_b is None:
                    raise ValueError(f"Incomplete LoRA pair for {target_name!r}: requires both lora_A and lora_B.")
                shape_a, shape_b = tuple(lora_a.shape), tuple(lora_b.shape)
                if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1] or shape_a[0] == 0:
                    raise ValueError(f"Incompatible LoRA shapes for {target_name!r}: A={shape_a}, B={shape_b}.")
                scale = _read_scalar_float(alpha_map[target_name]) / shape_a[0] if target_name in alpha_map else 1.0
                lora_pair = _LoRAPair(lora_a, lora_b, scale)
            targets[target_name] = _TargetContribution(
                lora_pair, delta_map.get(target_name), value_map.get(target_name)
            )

        self._targets = targets
        self.allow_partial_targets = allow_partial_targets
        self.name = name


# --- Online adapter planning, registration, and pure-PyTorch GPU merge ------


def _require_additive_dtype(dtype: torch.dtype) -> None:
    if dtype.is_floating_point and dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(f"Plain float target ({dtype}) does not support additive merges.")


def _validate_value_strength(parameter_name: str, value: CheckpointValue, strength: float) -> None:
    if strength == 1.0:
        return
    if isinstance(value, QuantizedWeightSpec):
        raise ValueError(
            f"Quantized complete-value adapter entry for {parameter_name!r} requires strength == 1.0; got {strength}."
        )
    if value.dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(
            f"Complete-value adapter entry for {parameter_name!r} with dtype {value.dtype} "
            f"requires strength == 1.0; got {strength}."
        )


@dataclass(frozen=True)
class _PlannedValue:
    strength: float
    source: CheckpointValue
    entry_id: int | None = None
    quantized: RegisteredQuantized | None = None


@dataclass(frozen=True)
class _PlannedLoRA:
    alpha: float
    lora_a: WeightSource
    lora_b: WeightSource
    a_entry_id: int
    b_entry_id: int


@dataclass(frozen=True)
class _PlannedDelta:
    strength: float
    source: WeightSource
    entry_id: int


@dataclass(frozen=True)
class ParameterPlan:
    value: _PlannedValue | None = None
    updates: tuple[_PlannedLoRA | _PlannedDelta, ...] = ()

    def collect_entry_ids(self, *, include_value: bool = True) -> list[int]:
        ids: list[int] = []
        if include_value and self.value is not None:
            if self.value.entry_id is not None:
                ids.append(self.value.entry_id)
            if self.value.quantized is not None:
                ids.extend(self.value.quantized.field_entry_ids)
        for update in self.updates:
            if isinstance(update, _PlannedLoRA):
                ids.extend((update.a_entry_id, update.b_entry_id))
            else:
                ids.append(update.entry_id)
        return ids


@dataclass(frozen=True)
class StagedParameterPlan:
    """Device staging buffers allocated for one :class:`ParameterPlan` (pure data, zero I/O)."""

    value_raw_buffers: Mapping[str, torch.Tensor] | None
    value_buffer: torch.Tensor | None
    update_buffers: tuple[tuple[torch.Tensor, torch.Tensor] | torch.Tensor, ...]


@dataclass(frozen=True)
class AdapterPlan:
    """Resolved per-parameter adapter schedule with monotonic `adapter_version`."""

    version: int
    per_parameter: Mapping[str, ParameterPlan]
    owned_memory_entry_ids: tuple[int, ...] = ()
    signature: tuple[object, ...] = ()

    @property
    def affected_parameters(self) -> frozenset[str]:
        return frozenset(self.per_parameter.keys())

    def collect_entry_ids(self, parameter_names: Iterable[str] | None = None) -> list[int]:
        names = self.per_parameter.keys() if parameter_names is None else parameter_names
        return [
            entry_id
            for name in names
            if (plan := self.per_parameter.get(name)) is not None
            for entry_id in plan.collect_entry_ids()
        ]


def _register_parameter_plan(
    store: HostStore,
    raw_value: tuple[float, CheckpointValue] | None,
    raw_updates: Sequence[tuple[float, _LoRAPair | None, WeightSource | None]],
    owned_entry_ids: list[int],
) -> ParameterPlan:
    planned_value: _PlannedValue | None = None
    if raw_value is not None:
        strength, source = raw_value
        if isinstance(source, QuantizedWeightSpec):
            registered = register_quantized(store, source)
            owned_entry_ids.extend(registered.owned_memory_entry_ids)
            validate_cpu_fields_if_required(store, registered)
            planned_value = _PlannedValue(strength, source, quantized=registered)
        else:
            planned_value = _PlannedValue(strength, source, entry_id=register_source(store, source, owned_entry_ids))

    updates: list[_PlannedLoRA | _PlannedDelta] = []
    for effective_strength, lora, delta in raw_updates:
        if lora is not None:
            updates.append(
                _PlannedLoRA(
                    effective_strength * lora.scale,
                    lora.lora_a,
                    lora.lora_b,
                    register_source(store, lora.lora_a, owned_entry_ids),
                    register_source(store, lora.lora_b, owned_entry_ids),
                )
            )
        if delta is not None:
            updates.append(_PlannedDelta(effective_strength, delta, register_source(store, delta, owned_entry_ids)))
    return ParameterPlan(planned_value, tuple(updates))


def _resolve_canonical_parameter(
    parameter_name: str,
    *,
    allow_partial: bool,
    known_parameters: frozenset[str],
    aliases: Mapping[str, str] | None,
    unsupported_parameters: Mapping[str, str] | None,
) -> str | None:
    canonical = aliases.get(parameter_name, parameter_name) if aliases else parameter_name
    unsupported_kind = unsupported_parameters.get(canonical) if unsupported_parameters else None
    if unsupported_kind is not None or canonical not in known_parameters:
        if allow_partial:
            return None
        if unsupported_kind is not None:
            raise ValueError(f"Cannot apply adapter to {unsupported_kind} parameter {parameter_name!r}.")
        raise KeyError(f"Adapter target {parameter_name!r} does not exist in model.")
    return canonical


def _build_weight_source_key(source: WeightSource) -> object:
    if isinstance(source, FileTensor):
        return ("file", source._get_identity_key(), source.shape, source.dtype)
    return ("tensor", id(source))


def _build_checkpoint_value_key(value: CheckpointValue) -> object:
    if isinstance(value, QuantizedWeightSpec):
        return (
            "quantized",
            value.weight_type,
            value.active_type,
            tuple(sorted((k, _build_weight_source_key(s)) for k, s in value.storage.items())),
            build_quantized_metadata_key(value.metadata),
        )
    return _build_weight_source_key(value)


def plan_adapters(
    adapters: Sequence[Adapter],
    strengths: Sequence[AdapterStrength] | None,
    *,
    store: HostStore,
    known_parameters: frozenset[str],
    aliases: Mapping[str, str] | None = None,
    unsupported_parameters: Mapping[str, str] | None = None,
    validate_value: Callable[[str, CheckpointValue], None] | None = None,
    current_plan: AdapterPlan | None = None,
    next_version: int = 1,
) -> tuple[AdapterPlan, bool]:
    """Validate, deduplicate against `current_plan`, and pre-register all adapter sources."""
    resolved_strengths: Sequence[AdapterStrength] = tuple(1.0 for _ in adapters) if strengths is None else strengths
    if len(resolved_strengths) != len(adapters):
        raise ValueError("strengths length must match adapters length.")

    raw_values: dict[str, tuple[float, CheckpointValue]] = {}
    raw_updates: dict[str, list[tuple[float, _LoRAPair | None, WeightSource | None]]] = {}
    signature_entries: list[object] = []

    for adapter, strength in zip(adapters, resolved_strengths, strict=True):
        for parameter_name, contrib in sorted(adapter._targets.items()):
            eff = resolve_path_strength(parameter_name, strength)
            if eff == 0.0:
                continue
            canonical = _resolve_canonical_parameter(
                parameter_name,
                allow_partial=adapter.allow_partial_targets,
                known_parameters=known_parameters,
                aliases=aliases,
                unsupported_parameters=unsupported_parameters,
            )
            if canonical is None:
                continue
            if contrib.value is not None:
                if canonical in raw_values:
                    raise ValueError(f"Conflicting active complete-value adapter entries for parameter {canonical!r}.")
                _validate_value_strength(canonical, contrib.value, eff)
                if validate_value is not None:
                    validate_value(canonical, contrib.value)
                raw_values[canonical] = (eff, contrib.value)
            if contrib.lora is not None or contrib.delta is not None:
                raw_updates.setdefault(canonical, []).append((eff, contrib.lora, contrib.delta))
            signature_entries.append(
                (
                    canonical,
                    eff,
                    None if contrib.value is None else _build_checkpoint_value_key(contrib.value),
                    None
                    if contrib.lora is None
                    else (
                        contrib.lora.scale,
                        _build_weight_source_key(contrib.lora.lora_a),
                        _build_weight_source_key(contrib.lora.lora_b),
                    ),
                    None if contrib.delta is None else _build_weight_source_key(contrib.delta),
                )
            )

    all_parameters = sorted(set(raw_values) | set(raw_updates))
    signature = tuple(signature_entries)
    if current_plan is not None and signature == current_plan.signature:
        return current_plan, False
    version = 0 if not all_parameters else next_version

    owned_entry_ids: list[int] = []
    try:
        per_parameter = {
            name: _register_parameter_plan(store, raw_values.get(name), raw_updates.get(name, ()), owned_entry_ids)
            for name in all_parameters
        }
    except BaseException:
        with contextlib.suppress(BaseException):
            unregister_entries(store, owned_entry_ids)
        raise
    return AdapterPlan(version, per_parameter, tuple(owned_entry_ids), signature), True


def allocate_plan_staging(
    plan: ParameterPlan, device: torch.device, *, value_prestaged: bool = False
) -> tuple[StagedParameterPlan, list[int], list[torch.Tensor]]:
    """Allocate all device staging buffers for `plan` and return `(staged, entry_ids, buffers)`."""
    entry_ids: list[int] = []
    buffers: list[torch.Tensor] = []
    value_raw_buffers: Mapping[str, torch.Tensor] | None = None
    value_buffer: torch.Tensor | None = None
    update_buffers: list[tuple[torch.Tensor, torch.Tensor] | torch.Tensor] = []

    with torch.inference_mode(False):
        pv = plan.value
        if pv is not None and not value_prestaged:
            if pv.quantized is not None:
                raw_bufs, active = allocate_quantized_buffers(pv.quantized, device)
                value_raw_buffers, value_buffer = raw_bufs, active
                entry_ids.extend(pv.quantized.field_entry_ids)
                buffers.extend(raw_bufs[name] for name in pv.quantized.field_names)
            else:
                assert not isinstance(pv.source, QuantizedWeightSpec)
                assert pv.entry_id is not None
                value_buffer = torch.empty(tuple(pv.source.shape), dtype=pv.source.dtype, device=device)
                entry_ids.append(pv.entry_id)
                buffers.append(value_buffer)

        for update in plan.updates:
            if isinstance(update, _PlannedLoRA):
                lora_a = torch.empty(tuple(update.lora_a.shape), dtype=update.lora_a.dtype, device=device)
                lora_b = torch.empty(tuple(update.lora_b.shape), dtype=update.lora_b.dtype, device=device)
                entry_ids.extend((update.a_entry_id, update.b_entry_id))
                buffers.extend((lora_a, lora_b))
                update_buffers.append((lora_a, lora_b))
            else:
                delta = torch.empty(tuple(update.source.shape), dtype=update.source.dtype, device=device)
                entry_ids.append(update.entry_id)
                buffers.append(delta)
                update_buffers.append(delta)

    return StagedParameterPlan(value_raw_buffers, value_buffer, tuple(update_buffers)), entry_ids, buffers


def _validate_update_shape(
    label: str, update_shape: tuple[int, ...], target_shape: tuple[int, ...], *, is_quantized: bool
) -> None:
    if is_quantized:
        if update_shape != target_shape:
            raise ValueError(f"Quantized {label} shape {update_shape} must exactly match {target_shape}.")
    elif tuple(torch.broadcast_shapes(update_shape, target_shape)) != target_shape:
        raise ValueError(f"Adapter update shape {update_shape} would expand target shape {target_shape}.")


def _resolve_staged_value(
    target: torch.Tensor,
    plan: ParameterPlan,
    staged: StagedParameterPlan,
    *,
    device: torch.device,
    value_prestaged: bool,
) -> torch.Tensor:
    pv = plan.value
    if pv is None:
        if target.device.type != "meta":
            return target
        _require_additive_dtype(target.dtype)
        with torch.inference_mode(False):
            return torch.zeros(target.shape, dtype=target.dtype, device=device)
    if not value_prestaged and pv.quantized is not None:
        assert staged.value_raw_buffers is not None
        assert staged.value_buffer is not None
        transcode_staged_on_stream(pv.quantized, staged.value_raw_buffers, staged.value_buffer)
        return staged.value_buffer
    output = target if value_prestaged else staged.value_buffer
    assert output is not None
    if pv.strength != 1.0:
        with torch.inference_mode(False), torch.no_grad():
            output.mul_(pv.strength)
    return output


def apply_staged_plan(
    target: torch.Tensor,
    plan: ParameterPlan,
    staged: StagedParameterPlan,
    *,
    device: torch.device,
    value_prestaged: bool = False,
) -> torch.Tensor:
    """Apply a staged :class:`ParameterPlan` (`value` first, then additive updates) using pure PyTorch."""
    output = _resolve_staged_value(target, plan, staged, device=device, value_prestaged=value_prestaged)
    if not plan.updates:
        return output

    is_quantized = isinstance(output, QuantizedWeight)
    capabilities = output.capabilities if is_quantized else None
    if not is_quantized:
        _require_additive_dtype(output.dtype)

    load_dtype = torch.bfloat16 if is_quantized else output.dtype
    target_shape = tuple(output.shape)

    with torch.inference_mode(False), torch.no_grad():
        for update, staged_buf in zip(plan.updates, staged.update_buffers, strict=True):
            if isinstance(update, _PlannedLoRA):
                assert isinstance(staged_buf, tuple)
                if capabilities is not None and not capabilities.addmm_update:
                    raise ValueError(f"Quantized weight {type(output).__name__} does not support LoRA merge.")
                raw_a, raw_b = staged_buf
                lora_a = raw_a if raw_a.dtype is load_dtype else raw_a.to(dtype=load_dtype)
                lora_b = raw_b if raw_b.dtype is load_dtype else raw_b.to(dtype=load_dtype)
                update_shape = (lora_b.shape[0], lora_a.shape[1])
                _validate_update_shape("LoRA", update_shape, target_shape, is_quantized=is_quantized)
                if is_quantized or (update_shape == target_shape and output.ndim == 2):
                    output.addmm_(lora_b, lora_a, alpha=update.alpha)
                else:
                    output.add_(torch.mm(lora_b, lora_a).mul_(update.alpha))
            else:
                assert isinstance(staged_buf, torch.Tensor)
                if capabilities is not None and not capabilities.add_update:
                    raise ValueError(
                        f"Quantized weight {type(output).__name__} does not support full-rank delta merge."
                    )
                delta = staged_buf if staged_buf.dtype is load_dtype else staged_buf.to(dtype=load_dtype)
                _validate_update_shape("delta", tuple(delta.shape), target_shape, is_quantized=is_quantized)
                output.add_(delta, alpha=update.strength)
    return output
