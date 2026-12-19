"""Online adapter hot-swapping: LoRA pairs, full-rank deltas, complete values, and quantized weights."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._packing import require_bool, require_finite_float
from ._quantized import (
    _RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)
from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec, WeightSource
from .weight_store import (
    WeightStore,
    _OnTicketFn,
    _register_source,
    _StageBatchFn,
    _transfer_tensors,
    _unregister_wids,
    _WeightGuard,
)

AdapterStrength = float | Mapping[str, float]

_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_ALPHA_SUFFIX = ".alpha"
_LORA_SUFFIXES = (_LORA_A_SUFFIX, _LORA_B_SUFFIX, _ALPHA_SUFFIX)

_SCALABLE_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float16, torch.bfloat16, torch.float32, torch.float64}
)


def _require_additive_dtype(dtype: torch.dtype) -> None:
    if dtype.is_floating_point and dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(f"Plain float target ({dtype}) does not support additive merges.")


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


def _validate_strength_path(path: str) -> None:
    if path == "":
        return
    if any(not seg or seg.strip() != seg for seg in path.split(".")):
        raise ValueError(f"Invalid adapter strength path: {path!r}")


def resolve_path_strength(param_name: str, strength: AdapterStrength) -> float:
    """Resolve effective strength for `param_name` via longest `.`-segment prefix match."""
    if not isinstance(strength, Mapping):
        return require_finite_float(strength, "Adapter strength")
    best_len = -1
    best_val = 0.0
    for prefix, raw_val in strength.items():
        _validate_strength_path(prefix)
        fval = require_finite_float(raw_val, "Adapter strength")
        if prefix == "":
            if best_len < 0:
                best_len = 0
                best_val = fval
        elif param_name == prefix or param_name.startswith(prefix + "."):
            seg_len = len(prefix)
            if seg_len > best_len:
                best_len = seg_len
                best_val = fval
    return best_val


_MAX_SCALAR_BYTES = 8


def _read_scalar_float(src: WeightSource) -> float:
    shape = tuple(src.shape)
    if math.prod(shape) != 1:
        raise ValueError(f"LoRA .alpha must be a 1-element scalar; got shape {shape}.")
    t = src.read_cpu(max_bytes=_MAX_SCALAR_BYTES) if isinstance(src, FileSlice) else src
    val = float(t.item())
    if not math.isfinite(val):
        raise ValueError(f"LoRA .alpha must be finite; got {val!r}.")
    return val


def _validate_value_strength(param_name: str, val: CheckpointValue, strength: float) -> None:
    if strength == 1.0:
        return
    if isinstance(val, QuantizedSpec):
        raise ValueError(
            f"Quantized complete-value adapter entry for {param_name!r} requires strength == 1.0; "
            f"got {strength}."
        )
    if val.dtype not in _SCALABLE_FLOAT_DTYPES:
        raise ValueError(
            f"Complete-value adapter entry for {param_name!r} with dtype {val.dtype} "
            f"requires strength == 1.0; got {strength}."
        )


def _parse_deltas(
    deltas: Mapping[str, WeightSource] | None,
) -> tuple[
    dict[str, WeightSource],
    dict[str, WeightSource],
    dict[str, WeightSource],
    dict[str, WeightSource],
]:
    lora_a_map: dict[str, WeightSource] = {}
    lora_b_map: dict[str, WeightSource] = {}
    alpha_map: dict[str, WeightSource] = {}
    delta_map: dict[str, WeightSource] = {}
    if deltas is None:
        return lora_a_map, lora_b_map, alpha_map, delta_map
    if not isinstance(deltas, Mapping):
        raise TypeError(f"deltas must be a Mapping or None; got {type(deltas).__name__}.")
    for key, val in deltas.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Adapter delta keys must be non-empty strings; got {key!r}.")
        if isinstance(val, (QuantizedSpec, QuantizedWeight)):
            raise ValueError(
                f"Additive adapter entry {key!r} cannot be quantized; pass quantized weights via values=."
            )
        if not isinstance(val, (FileSlice, torch.Tensor)):
            raise TypeError(
                f"Adapter delta {key!r} must be a Tensor or FileSlice; got {type(val).__name__}."
            )
        if key.endswith(_LORA_A_SUFFIX):
            lora_a_map[key[: -len(_LORA_A_SUFFIX)] + ".weight"] = val
        elif key.endswith(_LORA_B_SUFFIX):
            lora_b_map[key[: -len(_LORA_B_SUFFIX)] + ".weight"] = val
        elif key.endswith(_ALPHA_SUFFIX):
            alpha_map[key[: -len(_ALPHA_SUFFIX)] + ".weight"] = val
        else:
            delta_map[key] = val
    return lora_a_map, lora_b_map, alpha_map, delta_map


def _parse_values(
    values: Mapping[str, CheckpointValue] | None,
    delta_map: Mapping[str, WeightSource],
) -> dict[str, CheckpointValue]:
    value_map: dict[str, CheckpointValue] = {}
    if values is None:
        return value_map
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a Mapping or None; got {type(values).__name__}.")
    for key, val in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Adapter value keys must be non-empty strings; got {key!r}.")
        if key.endswith(_LORA_SUFFIXES):
            raise ValueError(
                f"Adapter value key {key!r} cannot use a LoRA suffix; pass LoRA entries via deltas=."
            )
        if key in delta_map:
            raise ValueError(f"Adapter target {key!r} cannot appear in both deltas and values.")
        if isinstance(val, QuantizedWeight):
            value_map[key] = QuantizedSpec.from_weight(val)
        elif isinstance(val, (FileSlice, QuantizedSpec, torch.Tensor)):
            value_map[key] = val
        else:
            raise TypeError(
                f"Adapter value {key!r} must be a Tensor, FileSlice, or QuantizedSpec; "
                f"got {type(val).__name__}."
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

        all_lora_targets = set(lora_a_map) | set(lora_b_map) | set(alpha_map)
        targets: dict[str, _TargetContribution] = {}

        for target_name in sorted(all_lora_targets | set(delta_map) | set(value_map)):
            lora_pair: _LoRAPair | None = None
            if target_name in all_lora_targets:
                a = lora_a_map.get(target_name)
                b = lora_b_map.get(target_name)
                if a is None or b is None:
                    raise ValueError(
                        f"Incomplete LoRA pair for {target_name!r}: requires both lora_A and lora_B."
                    )
                sa, sb = tuple(a.shape), tuple(b.shape)
                if len(sa) != 2 or len(sb) != 2 or sa[0] != sb[1] or sa[0] == 0:
                    raise ValueError(
                        f"Incompatible LoRA shapes for {target_name!r}: A={sa}, B={sb}."
                    )
                scale = (
                    _read_scalar_float(alpha_map[target_name]) / sa[0]
                    if target_name in alpha_map
                    else 1.0
                )
                lora_pair = _LoRAPair(lora_a=a, lora_b=b, scale=scale)
            targets[target_name] = _TargetContribution(
                lora=lora_pair,
                delta=delta_map.get(target_name),
                value=value_map.get(target_name),
            )

        self._targets = targets
        self.allow_partial_targets = allow_partial_targets
        self.name = name


@dataclass(frozen=True)
class _PlannedValue:
    strength: float
    source: CheckpointValue
    wid: int | None = None
    quantized: _RegisteredQuantized | None = None


@dataclass(frozen=True)
class _PlannedLoRA:
    alpha: float
    lora_a: WeightSource
    lora_b: WeightSource
    a_wid: int
    b_wid: int


@dataclass(frozen=True)
class _PlannedDelta:
    strength: float
    source: WeightSource
    wid: int


@dataclass(frozen=True)
class _ParamPlan:
    value: _PlannedValue | None = None
    updates: tuple[_PlannedLoRA | _PlannedDelta, ...] = ()


@dataclass(frozen=True)
class _AdapterPlan:
    """Resolved per-parameter adapter schedule with monotonic `adapter_epoch`."""

    epoch: int
    per_param: Mapping[str, _ParamPlan]
    owned_mem_wids: tuple[int, ...] = ()
    signature: tuple[object, ...] = ()

    @property
    def affected_params(self) -> frozenset[str]:
        return frozenset(self.per_param.keys())

    def weight_ids(self, param_names: Iterable[str] | None = None) -> list[int]:
        """Return all `WeightStore` IDs referenced by `param_names` (or the full plan)."""
        names = self.per_param.keys() if param_names is None else param_names
        wids: list[int] = []
        for name in names:
            pp = self.per_param.get(name)
            if pp is None:
                continue
            if pp.value is not None:
                if pp.value.wid is not None:
                    wids.append(pp.value.wid)
                if pp.value.quantized is not None:
                    wids.extend(pp.value.quantized.slot_weight_ids)
            for upd in pp.updates:
                if isinstance(upd, _PlannedLoRA):
                    wids.append(upd.a_wid)
                    wids.append(upd.b_wid)
                else:
                    wids.append(upd.wid)
        return wids


def _register_param_plan(
    store: WeightStore,
    raw_value: tuple[float, CheckpointValue] | None,
    raw_updates: Sequence[tuple[float, _LoRAPair | None, WeightSource | None]],
    owned_wids: list[int],
) -> _ParamPlan:
    planned_val: _PlannedValue | None = None
    if raw_value is not None:
        strength, src = raw_value
        if isinstance(src, QuantizedSpec):
            reg = register_quantized(store, src)
            owned_wids.extend(reg.owned_mem_weight_ids)
            validate_cpu_slots_if_required(store, reg)
            planned_val = _PlannedValue(strength=strength, source=src, quantized=reg)
        else:
            wid = _register_source(store, src, owned_wids)
            planned_val = _PlannedValue(strength=strength, source=src, wid=wid)

    updates: list[_PlannedLoRA | _PlannedDelta] = []
    for eff, lora, delta in raw_updates:
        if lora is not None:
            a_wid = _register_source(store, lora.lora_a, owned_wids)
            b_wid = _register_source(store, lora.lora_b, owned_wids)
            updates.append(
                _PlannedLoRA(
                    alpha=eff * lora.scale,
                    lora_a=lora.lora_a,
                    lora_b=lora.lora_b,
                    a_wid=a_wid,
                    b_wid=b_wid,
                )
            )
        if delta is not None:
            d_wid = _register_source(store, delta, owned_wids)
            updates.append(_PlannedDelta(strength=eff, source=delta, wid=d_wid))
    return _ParamPlan(value=planned_val, updates=tuple(updates))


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
    if isinstance(src, FileSlice):
        return ("file", src._identity_key(), src.shape, src.dtype)
    return ("tensor", id(src))


def _checkpoint_value_key(val: CheckpointValue) -> object:
    if isinstance(val, QuantizedSpec):
        return (
            "quant",
            val.wrapper_type,
            val.active_type,
            tuple(sorted((k, _weight_source_key(s)) for k, s in val.storage.items())),
            repr(sorted(val.metadata.items())),
        )
    return _weight_source_key(val)


def _plan_adapters(
    adapters: Sequence[Adapter],
    strengths: Sequence[AdapterStrength] | None,
    *,
    store: WeightStore,
    known_params: frozenset[str],
    aliases: Mapping[str, str] | None = None,
    unsupported_params: Mapping[str, str] | None = None,
    validate_value: Callable[[str, CheckpointValue], None] | None = None,
    current_plan: _AdapterPlan | None = None,
    next_epoch: int = 1,
) -> tuple[_AdapterPlan, bool]:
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
    epoch = 0 if not all_params else next_epoch

    owned_wids: list[int] = []
    try:
        per_param = {
            param_name: _register_param_plan(
                store, raw_values.get(param_name), raw_updates.get(param_name, ()), owned_wids
            )
            for param_name in all_params
        }
    except BaseException:
        with contextlib.suppress(BaseException):
            _unregister_wids(store, owned_wids)
        raise

    return (
        _AdapterPlan(
            epoch=epoch,
            per_param=per_param,
            owned_mem_wids=tuple(owned_wids),
            signature=signature,
        ),
        True,
    )


def _release_adapter_plan(
    plan: _AdapterPlan,
    store: WeightStore,
    *,
    guard: _WeightGuard | None = None,
) -> None:
    """Unregister private CPU weight IDs owned by `plan` from `store`."""
    _unregister_wids(store, plan.owned_mem_wids, guard=guard)


def _load_source_to_device(
    src: WeightSource,
    device: torch.device,
    dtype: torch.dtype,
    *,
    wid: int,
    store: WeightStore,
    stream: int,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> torch.Tensor:
    with torch.inference_mode(False):
        buf = torch.empty(tuple(src.shape), dtype=src.dtype, device=device)
    _transfer_tensors(
        store,
        (wid,),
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
    store: WeightStore,
    stream: int,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> torch.Tensor:
    if val.quantized is not None:
        reg = val.quantized
        raw_bufs, active = allocate_quantized_buffers(reg, device)
        _transfer_tensors(
            store,
            reg.slot_weight_ids,
            [raw_bufs[name] for name in reg.slot_names],
            device=device,
            stream=stream,
            stage_fn=stage_fn,
            on_ticket=on_ticket,
        )
        transcode_staged_on_stream(reg, raw_bufs, active)
        return active

    assert not isinstance(val.source, QuantizedSpec)
    assert val.wid is not None
    out = _load_source_to_device(
        val.source,
        device,
        val.source.dtype,
        wid=val.wid,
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
    store: WeightStore,
    stream: int,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> torch.Tensor:
    is_quant = isinstance(target, QuantizedWeight)
    caps = target.capabilities if is_quant else None
    if not is_quant:
        _require_additive_dtype(target.dtype)

    device = target.device
    load_dtype = torch.bfloat16 if is_quant else target.dtype
    target_shape = tuple(target.shape)

    def _load(src: WeightSource, wid: int) -> torch.Tensor:
        return _load_source_to_device(
            src,
            device,
            load_dtype,
            wid=wid,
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
                a, b = _load(upd.lora_a, upd.a_wid), _load(upd.lora_b, upd.b_wid)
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
                d = _load(upd.source, upd.wid)
                _check_update_shape("delta", tuple(d.shape), target_shape, is_quant=is_quant)
                target.add_(d, alpha=upd.strength)
    return target


def _apply_param_plan(
    target: torch.Tensor,
    param_plan: _ParamPlan,
    *,
    value_prestaged: bool = False,
    store: WeightStore,
    stream: int,
    device: torch.device,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> torch.Tensor:
    """Apply a resolved :class:`_ParamPlan` (`value` first, then additive updates) onto `target`."""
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
