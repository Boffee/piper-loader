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
    OnTicketFn,
    StageBatchFn,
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


def _validate_value_strength(param_name: str, val: CheckpointValue, strength: float) -> None:
    if strength == 1.0:
        return
    if isinstance(val, QuantizedWeightSpec):
        raise ValueError(
            f"Quantized complete-value adapter entry for {param_name!r} requires strength == 1.0; "
            f"got {strength}."
        )
    if val.dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(
            f"Complete-value adapter entry for {param_name!r} with dtype {val.dtype} "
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
class ParamPlan:
    value: _PlannedValue | None = None
    updates: tuple[_PlannedLoRA | _PlannedDelta, ...] = ()


@dataclass(frozen=True)
class AdapterPlan:
    """Resolved per-parameter adapter schedule with monotonic `adapter_version`."""

    version: int
    per_param: Mapping[str, ParamPlan]
    owned_mem_entry_ids: tuple[int, ...] = ()
    signature: tuple[object, ...] = ()

    @property
    def affected_params(self) -> frozenset[str]:
        return frozenset(self.per_param.keys())

    def entry_ids(self, param_names: Iterable[str] | None = None) -> list[int]:
        """Return all `HostStore` IDs referenced by `param_names` (or the full plan)."""
        names = self.per_param.keys() if param_names is None else param_names
        ids: list[int] = []
        for name in names:
            pp = self.per_param.get(name)
            if pp is None:
                continue
            if pp.value is not None:
                if pp.value.entry_id is not None:
                    ids.append(pp.value.entry_id)
                if pp.value.quantized is not None:
                    ids.extend(pp.value.quantized.slot_entry_ids)
            for upd in pp.updates:
                if isinstance(upd, _PlannedLoRA):
                    ids.append(upd.a_entry_id)
                    ids.append(upd.b_entry_id)
                else:
                    ids.append(upd.entry_id)
        return ids


def _register_param_plan(
    store: HostStore,
    raw_value: tuple[float, CheckpointValue] | None,
    raw_updates: Sequence[tuple[float, _LoRAPair | None, WeightSource | None]],
    owned_entry_ids: list[int],
) -> ParamPlan:
    planned_val: _PlannedValue | None = None
    if raw_value is not None:
        strength, src = raw_value
        if isinstance(src, QuantizedWeightSpec):
            reg = register_quantized(store, src)
            owned_entry_ids.extend(reg.owned_mem_entry_ids)
            validate_cpu_slots_if_required(store, reg)
            planned_val = _PlannedValue(strength=strength, source=src, quantized=reg)
        else:
            entry_id = register_source(store, src, owned_entry_ids)
            planned_val = _PlannedValue(strength=strength, source=src, entry_id=entry_id)

    updates: list[_PlannedLoRA | _PlannedDelta] = []
    for eff, lora, delta in raw_updates:
        if lora is not None:
            a_entry_id = register_source(store, lora.lora_a, owned_entry_ids)
            b_entry_id = register_source(store, lora.lora_b, owned_entry_ids)
            updates.append(
                _PlannedLoRA(
                    alpha=eff * lora.scale,
                    lora_a=lora.lora_a,
                    lora_b=lora.lora_b,
                    a_entry_id=a_entry_id,
                    b_entry_id=b_entry_id,
                )
            )
        if delta is not None:
            d_entry_id = register_source(store, delta, owned_entry_ids)
            updates.append(_PlannedDelta(strength=eff, source=delta, entry_id=d_entry_id))
    return ParamPlan(value=planned_val, updates=tuple(updates))


def _resolve_canonical_param(
    param_name: str,
    *,
    allow_partial: bool,
    known_params: frozenset[str],
    aliases: Mapping[str, str] | None,
    unsupported_params: Mapping[str, str] | None,
) -> str | None:
    canonical = aliases.get(param_name, param_name) if aliases else param_name
    unsupported_kind = unsupported_params.get(canonical) if unsupported_params else None
    if unsupported_kind is not None or canonical not in known_params:
        if allow_partial:
            return None
        if unsupported_kind is not None:
            raise ValueError(
                f"Cannot apply adapter to {unsupported_kind} parameter {param_name!r}."
            )
        raise KeyError(f"Adapter target {param_name!r} does not exist in model.")
    return canonical


def _weight_source_key(src: WeightSource) -> object:
    if isinstance(src, FileTensor):
        return ("file", src._identity_key(), src.shape, src.dtype)
    return ("tensor", id(src))


def _checkpoint_value_key(val: CheckpointValue) -> object:
    if isinstance(val, QuantizedWeightSpec):
        return (
            "quant",
            val.weight_type,
            val.active_type,
            tuple(sorted((k, _weight_source_key(s)) for k, s in val.storage.items())),
            repr(sorted(val.metadata.items())),
        )
    return _weight_source_key(val)


def plan_adapters(
    adapters: Sequence[Adapter],
    strengths: Sequence[AdapterStrength] | None,
    *,
    store: HostStore,
    known_params: frozenset[str],
    aliases: Mapping[str, str] | None = None,
    unsupported_params: Mapping[str, str] | None = None,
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
    sig_entries: list[object] = []

    for adapter, strength in zip(adapters, resolved_strengths, strict=True):
        for param_name, contrib in sorted(adapter._targets.items()):
            eff = resolve_path_strength(param_name, strength)
            if eff == 0.0:
                continue
            canonical = _resolve_canonical_param(
                param_name,
                allow_partial=adapter.allow_partial_targets,
                known_params=known_params,
                aliases=aliases,
                unsupported_params=unsupported_params,
            )
            if canonical is None:
                continue
            if contrib.value is not None:
                if canonical in raw_values:
                    raise ValueError(
                        f"Conflicting active complete-value adapter entries for parameter {canonical!r}."
                    )
                _validate_value_strength(canonical, contrib.value, eff)
                if validate_value is not None:
                    validate_value(canonical, contrib.value)
                raw_values[canonical] = (eff, contrib.value)
            if contrib.lora is not None or contrib.delta is not None:
                raw_updates.setdefault(canonical, []).append((eff, contrib.lora, contrib.delta))
            sig_entries.append(
                (
                    canonical,
                    eff,
                    None if contrib.value is None else _checkpoint_value_key(contrib.value),
                    None
                    if contrib.lora is None
                    else (
                        contrib.lora.scale,
                        _weight_source_key(contrib.lora.lora_a),
                        _weight_source_key(contrib.lora.lora_b),
                    ),
                    None if contrib.delta is None else _weight_source_key(contrib.delta),
                )
            )

    all_params = sorted(set(raw_values) | set(raw_updates))
    signature = tuple(sig_entries)
    if current_plan is not None and signature == current_plan.signature:
        return current_plan, False
    version = 0 if not all_params else next_version

    owned_entry_ids: list[int] = []
    try:
        per_param = {
            param_name: _register_param_plan(
                store, raw_values.get(param_name), raw_updates.get(param_name, ()), owned_entry_ids
            )
            for param_name in all_params
        }
    except BaseException:
        with contextlib.suppress(BaseException):
            unregister_entries(store, owned_entry_ids)
        raise

    return (
        AdapterPlan(
            version=version,
            per_param=per_param,
            owned_mem_entry_ids=tuple(owned_entry_ids),
            signature=signature,
        ),
        True,
    )


def _load_source_to_device(
    src: WeightSource,
    device: torch.device,
    dtype: torch.dtype,
    *,
    entry_id: int,
    store: HostStore,
    stream: int,
    stage_fn: StageBatchFn | None = None,
    on_ticket: OnTicketFn | None = None,
) -> torch.Tensor:
    with torch.inference_mode(False):
        buf = torch.empty(tuple(src.shape), dtype=src.dtype, device=device)
    transfer_tensors(
        store,
        (entry_id,),
        (buf,),
        device=device,
        stream=stream,
        stage_fn=stage_fn,
        on_ticket=on_ticket,
    )
    return buf if buf.dtype is dtype else buf.to(dtype=dtype)


def _materialize_value(
    val: _PlannedValue,
    *,
    device: torch.device,
    store: HostStore,
    stream: int,
    stage_fn: StageBatchFn | None = None,
    on_ticket: OnTicketFn | None = None,
) -> torch.Tensor:
    if val.quantized is not None:
        reg = val.quantized
        raw_bufs, active = allocate_quantized_buffers(reg, device)
        transfer_tensors(
            store,
            reg.slot_entry_ids,
            [raw_bufs[name] for name in reg.slot_names],
            device=device,
            stream=stream,
            stage_fn=stage_fn,
            on_ticket=on_ticket,
        )
        transcode_staged_on_stream(reg, raw_bufs, active)
        return active

    assert not isinstance(val.source, QuantizedWeightSpec)
    assert val.entry_id is not None
    out = _load_source_to_device(
        val.source,
        device,
        val.source.dtype,
        entry_id=val.entry_id,
        store=store,
        stream=stream,
        stage_fn=stage_fn,
        on_ticket=on_ticket,
    )
    if val.strength != 1.0:
        with torch.inference_mode(False), torch.no_grad():
            out.mul_(val.strength)
    return out


def _check_update_shape(
    label: str, update_shape: tuple[int, ...], target_shape: tuple[int, ...], *, is_quant: bool
) -> None:
    if is_quant:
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
    stage_fn: StageBatchFn | None = None,
    on_ticket: OnTicketFn | None = None,
) -> torch.Tensor:
    is_quant = isinstance(target, QuantizedWeight)
    caps = target.capabilities if is_quant else None
    if not is_quant:
        _require_additive_dtype(target.dtype)

    device = target.device
    load_dtype = torch.bfloat16 if is_quant else target.dtype
    target_shape = tuple(target.shape)

    def _load(src: WeightSource, entry_id: int) -> torch.Tensor:
        return _load_source_to_device(
            src,
            device,
            load_dtype,
            entry_id=entry_id,
            store=store,
            stream=stream,
            stage_fn=stage_fn,
            on_ticket=on_ticket,
        )

    with torch.inference_mode(False), torch.no_grad():
        for upd in updates:
            if isinstance(upd, _PlannedLoRA):
                if caps is not None and not caps.addmm_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support LoRA merge."
                    )
                a, b = _load(upd.lora_a, upd.a_entry_id), _load(upd.lora_b, upd.b_entry_id)
                update_shape = (b.shape[0], a.shape[1])
                _check_update_shape("LoRA", update_shape, target_shape, is_quant=is_quant)
                if is_quant or (update_shape == target_shape and target.ndim == 2):
                    target.addmm_(b, a, alpha=upd.alpha)
                else:
                    target.add_(torch.mm(b, a).mul_(upd.alpha))
            else:
                if caps is not None and not caps.add_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support full-rank delta merge."
                    )
                d = _load(upd.source, upd.entry_id)
                _check_update_shape("delta", tuple(d.shape), target_shape, is_quant=is_quant)
                target.add_(d, alpha=upd.strength)
    return target


def apply_param_plan(
    target: torch.Tensor,
    param_plan: ParamPlan,
    *,
    value_prestaged: bool = False,
    store: HostStore,
    stream: int,
    device: torch.device,
    stage_fn: StageBatchFn | None = None,
    on_ticket: OnTicketFn | None = None,
) -> torch.Tensor:
    """Apply a resolved :class:`ParamPlan` (`value` first, then additive updates) onto `target`."""
    val = param_plan.value
    if val is not None:
        out = (
            target
            if value_prestaged
            else _materialize_value(
                val,
                device=device,
                store=store,
                stream=stream,
                stage_fn=stage_fn,
                on_ticket=on_ticket,
            )
        )
        if value_prestaged and val.strength != 1.0:
            with torch.inference_mode(False), torch.no_grad():
                out.mul_(val.strength)
    elif target.device.type == "meta":
        _require_additive_dtype(target.dtype)
        with torch.inference_mode(False):
            out = torch.zeros(target.shape, dtype=target.dtype, device=device)
    else:
        out = target

    if not param_plan.updates:
        return out
    return _apply_updates(
        out,
        param_plan.updates,
        store=store,
        stream=stream,
        stage_fn=stage_fn,
        on_ticket=on_ticket,
    )
