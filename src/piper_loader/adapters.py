"""Declarative host adapters: LoRA pairs, full-rank deltas, and complete parameter values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight

from ._packing import require_bool, require_finite_float
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec, WeightSource

AdapterStrength = float | Mapping[str, float]

_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_ALPHA_SUFFIX = ".alpha"
_LORA_SUFFIXES = (_LORA_A_SUFFIX, _LORA_B_SUFFIX, _ALPHA_SUFFIX)
_MAX_SCALAR_BYTES = 8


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
    if any(not segment or segment.strip() != segment for segment in path.split(".")):
        raise ValueError(f"Invalid adapter strength path: {path!r}")


def resolve_path_strength(parameter_name: str, strength: AdapterStrength) -> float:
    """Resolve effective strength for `parameter_name` via longest `.`-segment prefix match."""
    if not isinstance(strength, Mapping):
        return require_finite_float(strength, "Adapter strength")
    best_length = -1
    best_value = 0.0
    for prefix, raw_value in strength.items():
        _validate_strength_path(prefix)
        parsed = require_finite_float(raw_value, "Adapter strength")
        if prefix == "":
            if best_length < 0:
                best_length = 0
                best_value = parsed
        elif parameter_name == prefix or parameter_name.startswith(prefix + "."):
            prefix_length = len(prefix)
            if prefix_length > best_length:
                best_length = prefix_length
                best_value = parsed
    return best_value


def _read_scalar_float(source: WeightSource) -> float:
    shape = tuple(source.shape)
    if math.prod(shape) != 1:
        raise ValueError(f"LoRA .alpha must be a 1-element scalar; got shape {shape}.")
    tensor = (
        source.read_cpu(max_bytes=_MAX_SCALAR_BYTES) if isinstance(source, FileTensor) else source
    )
    value = float(tensor.item())
    if not math.isfinite(value):
        raise ValueError(f"LoRA .alpha must be finite; got {value!r}.")
    return value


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
    for key, value in deltas.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Adapter delta keys must be non-empty strings; got {key!r}.")
        if isinstance(value, (QuantizedWeightSpec, QuantizedWeight)):
            raise ValueError(
                f"Additive adapter entry {key!r} cannot be quantized; pass quantized weights via values=."
            )
        if not isinstance(value, (FileTensor, torch.Tensor)):
            raise TypeError(
                f"Adapter delta {key!r} must be a Tensor or FileTensor; got {type(value).__name__}."
            )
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
    values: Mapping[str, CheckpointValue] | None,
    delta_map: Mapping[str, WeightSource],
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
            raise ValueError(
                f"Adapter value key {key!r} cannot use a LoRA suffix; pass LoRA entries via deltas=."
            )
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

        all_lora_targets = set(lora_a_map) | set(lora_b_map) | set(alpha_map)
        targets: dict[str, _TargetContribution] = {}

        for target_name in sorted(all_lora_targets | set(delta_map) | set(value_map)):
            lora_pair: _LoRAPair | None = None
            if target_name in all_lora_targets:
                lora_a = lora_a_map.get(target_name)
                lora_b = lora_b_map.get(target_name)
                if lora_a is None or lora_b is None:
                    raise ValueError(
                        f"Incomplete LoRA pair for {target_name!r}: requires both lora_A and lora_B."
                    )
                shape_a, shape_b = tuple(lora_a.shape), tuple(lora_b.shape)
                if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1] or shape_a[0] == 0:
                    raise ValueError(
                        f"Incompatible LoRA shapes for {target_name!r}: A={shape_a}, B={shape_b}."
                    )
                scale = (
                    _read_scalar_float(alpha_map[target_name]) / shape_a[0]
                    if target_name in alpha_map
                    else 1.0
                )
                lora_pair = _LoRAPair(lora_a=lora_a, lora_b=lora_b, scale=scale)
            targets[target_name] = _TargetContribution(
                lora=lora_pair,
                delta=delta_map.get(target_name),
                value=value_map.get(target_name),
            )

        self._targets = targets
        self.allow_partial_targets = allow_partial_targets
        self.name = name
