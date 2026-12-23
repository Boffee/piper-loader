"""Internal online adapter planning, registration, and GPU merge engine."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)
from ._staging import (
    OnTicketCallback,
    StageBatchCallback,
    register_source,
    transfer_tensors,
    unregister_entries,
)
from .adapters import Adapter, AdapterStrength, _LoRAPair, resolve_path_strength
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec, WeightSource
from .host_store import HostStore

_SCALABLE_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)


def _require_additive_dtype(dtype: torch.dtype) -> None:
    if dtype.is_floating_point and dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(f"Plain float target ({dtype}) does not support additive merges.")


def _validate_value_strength(
    parameter_name: str, value: CheckpointValue, strength: float
) -> None:
    if strength == 1.0:
        return
    if isinstance(value, QuantizedWeightSpec):
        raise ValueError(
            f"Quantized complete-value adapter entry for {parameter_name!r} requires strength == 1.0; "
            f"got {strength}."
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
        """Return all `HostStore` IDs referenced by `parameter_names` (or the full plan)."""
        names = self.per_parameter.keys() if parameter_names is None else parameter_names
        ids: list[int] = []
        for name in names:
            plan = self.per_parameter.get(name)
            if plan is None:
                continue
            if plan.value is not None:
                if plan.value.entry_id is not None:
                    ids.append(plan.value.entry_id)
                if plan.value.quantized is not None:
                    ids.extend(plan.value.quantized.slot_entry_ids)
            for update in plan.updates:
                if isinstance(update, _PlannedLoRA):
                    ids.append(update.a_entry_id)
                    ids.append(update.b_entry_id)
                else:
                    ids.append(update.entry_id)
        return ids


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
            validate_cpu_slots_if_required(store, registered)
            planned_value = _PlannedValue(strength=strength, source=source, quantized=registered)
        else:
            entry_id = register_source(store, source, owned_entry_ids)
            planned_value = _PlannedValue(strength=strength, source=source, entry_id=entry_id)

    updates: list[_PlannedLoRA | _PlannedDelta] = []
    for effective_strength, lora, delta in raw_updates:
        if lora is not None:
            a_entry_id = register_source(store, lora.lora_a, owned_entry_ids)
            b_entry_id = register_source(store, lora.lora_b, owned_entry_ids)
            updates.append(
                _PlannedLoRA(
                    alpha=effective_strength * lora.scale,
                    lora_a=lora.lora_a,
                    lora_b=lora.lora_b,
                    a_entry_id=a_entry_id,
                    b_entry_id=b_entry_id,
                )
            )
        if delta is not None:
            delta_entry_id = register_source(store, delta, owned_entry_ids)
            updates.append(
                _PlannedDelta(strength=effective_strength, source=delta, entry_id=delta_entry_id)
            )
    return ParameterPlan(value=planned_value, updates=tuple(updates))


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
            raise ValueError(
                f"Cannot apply adapter to {unsupported_kind} parameter {parameter_name!r}."
            )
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
            tuple(
                sorted(
                    (slot_name, _build_weight_source_key(slot_source))
                    for slot_name, slot_source in value.storage.items()
                )
            ),
            repr(sorted(value.metadata.items())),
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
    resolved_strengths: Sequence[AdapterStrength] = (
        tuple(1.0 for _ in adapters) if strengths is None else strengths
    )
    if len(resolved_strengths) != len(adapters):
        raise ValueError("strengths length must match adapters length.")

    raw_values: dict[str, tuple[float, CheckpointValue]] = {}
    raw_updates: dict[str, list[tuple[float, _LoRAPair | None, WeightSource | None]]] = {}
    signature_entries: list[object] = []

    for adapter, strength in zip(adapters, resolved_strengths, strict=True):
        for parameter_name, contribution in sorted(adapter._targets.items()):
            effective_strength = resolve_path_strength(parameter_name, strength)
            if effective_strength == 0.0:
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
            if contribution.value is not None:
                if canonical in raw_values:
                    raise ValueError(
                        f"Conflicting active complete-value adapter entries for parameter {canonical!r}."
                    )
                _validate_value_strength(canonical, contribution.value, effective_strength)
                if validate_value is not None:
                    validate_value(canonical, contribution.value)
                raw_values[canonical] = (effective_strength, contribution.value)
            if contribution.lora is not None or contribution.delta is not None:
                raw_updates.setdefault(canonical, []).append(
                    (effective_strength, contribution.lora, contribution.delta)
                )
            signature_entries.append(
                (
                    canonical,
                    effective_strength,
                    None
                    if contribution.value is None
                    else _build_checkpoint_value_key(contribution.value),
                    None
                    if contribution.lora is None
                    else (
                        contribution.lora.scale,
                        _build_weight_source_key(contribution.lora.lora_a),
                        _build_weight_source_key(contribution.lora.lora_b),
                    ),
                    None
                    if contribution.delta is None
                    else _build_weight_source_key(contribution.delta),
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
            parameter_name: _register_parameter_plan(
                store,
                raw_values.get(parameter_name),
                raw_updates.get(parameter_name, ()),
                owned_entry_ids,
            )
            for parameter_name in all_parameters
        }
    except BaseException:
        with contextlib.suppress(BaseException):
            unregister_entries(store, owned_entry_ids)
        raise

    return (
        AdapterPlan(
            version=version,
            per_parameter=per_parameter,
            owned_memory_entry_ids=tuple(owned_entry_ids),
            signature=signature,
        ),
        True,
    )


def _load_source_to_device(
    source: WeightSource,
    device: torch.device,
    dtype: torch.dtype,
    *,
    entry_id: int,
    store: HostStore,
    stream: int,
    stage_callback: StageBatchCallback | None = None,
    on_ticket: OnTicketCallback | None = None,
) -> torch.Tensor:
    with torch.inference_mode(False):
        buffer = torch.empty(tuple(source.shape), dtype=source.dtype, device=device)
    transfer_tensors(
        store,
        (entry_id,),
        (buffer,),
        device=device,
        stream=stream,
        stage_callback=stage_callback,
        on_ticket=on_ticket,
    )
    return buffer if buffer.dtype is dtype else buffer.to(dtype=dtype)


def _materialize_value(
    planned_value: _PlannedValue,
    *,
    device: torch.device,
    store: HostStore,
    stream: int,
    stage_callback: StageBatchCallback | None = None,
    on_ticket: OnTicketCallback | None = None,
) -> torch.Tensor:
    if planned_value.quantized is not None:
        registered = planned_value.quantized
        raw_buffers, active = allocate_quantized_buffers(registered, device)
        transfer_tensors(
            store,
            registered.slot_entry_ids,
            [raw_buffers[name] for name in registered.slot_names],
            device=device,
            stream=stream,
            stage_callback=stage_callback,
            on_ticket=on_ticket,
        )
        transcode_staged_on_stream(registered, raw_buffers, active)
        return active

    assert not isinstance(planned_value.source, QuantizedWeightSpec)
    assert planned_value.entry_id is not None
    output = _load_source_to_device(
        planned_value.source,
        device,
        planned_value.source.dtype,
        entry_id=planned_value.entry_id,
        store=store,
        stream=stream,
        stage_callback=stage_callback,
        on_ticket=on_ticket,
    )
    if planned_value.strength != 1.0:
        with torch.inference_mode(False), torch.no_grad():
            output.mul_(planned_value.strength)
    return output


def _validate_update_shape(
    label: str,
    update_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
    *,
    is_quantized: bool,
) -> None:
    if is_quantized:
        if update_shape != target_shape:
            raise ValueError(
                f"Quantized {label} shape {update_shape} must exactly match {target_shape}."
            )
    elif tuple(torch.broadcast_shapes(update_shape, target_shape)) != target_shape:
        raise ValueError(
            f"Adapter update shape {update_shape} would expand target shape {target_shape}."
        )


def _apply_updates(
    target: torch.Tensor,
    updates: Sequence[_PlannedLoRA | _PlannedDelta],
    *,
    store: HostStore,
    stream: int,
    stage_callback: StageBatchCallback | None = None,
    on_ticket: OnTicketCallback | None = None,
) -> torch.Tensor:
    is_quantized = isinstance(target, QuantizedWeight)
    capabilities = target.capabilities if is_quantized else None
    if not is_quantized:
        _require_additive_dtype(target.dtype)

    device = target.device
    load_dtype = torch.bfloat16 if is_quantized else target.dtype
    target_shape = tuple(target.shape)

    def _load(source: WeightSource, entry_id: int) -> torch.Tensor:
        return _load_source_to_device(
            source,
            device,
            load_dtype,
            entry_id=entry_id,
            store=store,
            stream=stream,
            stage_callback=stage_callback,
            on_ticket=on_ticket,
        )

    with torch.inference_mode(False), torch.no_grad():
        for update in updates:
            if isinstance(update, _PlannedLoRA):
                if capabilities is not None and not capabilities.addmm_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support LoRA merge."
                    )
                lora_a, lora_b = (
                    _load(update.lora_a, update.a_entry_id),
                    _load(update.lora_b, update.b_entry_id),
                )
                update_shape = (lora_b.shape[0], lora_a.shape[1])
                _validate_update_shape(
                    "LoRA", update_shape, target_shape, is_quantized=is_quantized
                )
                if is_quantized or (update_shape == target_shape and target.ndim == 2):
                    target.addmm_(lora_b, lora_a, alpha=update.alpha)
                else:
                    target.add_(torch.mm(lora_b, lora_a).mul_(update.alpha))
            else:
                if capabilities is not None and not capabilities.add_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support full-rank delta merge."
                    )
                delta = _load(update.source, update.entry_id)
                _validate_update_shape(
                    "delta", tuple(delta.shape), target_shape, is_quantized=is_quantized
                )
                target.add_(delta, alpha=update.strength)
    return target


def apply_parameter_plan(
    target: torch.Tensor,
    parameter_plan: ParameterPlan,
    *,
    value_prestaged: bool = False,
    store: HostStore,
    stream: int,
    device: torch.device,
    stage_callback: StageBatchCallback | None = None,
    on_ticket: OnTicketCallback | None = None,
) -> torch.Tensor:
    """Apply a resolved :class:`ParameterPlan` (`value` first, then additive updates) onto `target`."""
    planned_value = parameter_plan.value
    if planned_value is not None:
        output = (
            target
            if value_prestaged
            else _materialize_value(
                planned_value,
                device=device,
                store=store,
                stream=stream,
                stage_callback=stage_callback,
                on_ticket=on_ticket,
            )
        )
        if value_prestaged and planned_value.strength != 1.0:
            with torch.inference_mode(False), torch.no_grad():
                output.mul_(planned_value.strength)
    elif target.device.type == "meta":
        _require_additive_dtype(target.dtype)
        with torch.inference_mode(False):
            output = torch.zeros(target.shape, dtype=target.dtype, device=device)
    else:
        output = target

    if not parameter_plan.updates:
        return output
    return _apply_updates(
        output,
        parameter_plan.updates,
        store=store,
        stream=stream,
        stage_callback=stage_callback,
        on_ticket=on_ticket,
    )
