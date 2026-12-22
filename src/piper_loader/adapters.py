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


def _read_scalar_float(src: WeightSource) -> float:
    shape = tuple(src.shape)
    if math.prod(shape) != 1:
        raise ValueError(f"LoRA .alpha must be a 1-element scalar; got shape {shape}.")
    t = src.read_cpu(max_bytes=_MAX_SCALAR_BYTES) if isinstance(src, FileTensor) else src
    val = float(t.item())
    if not math.isfinite(val):
        raise ValueError(f"LoRA .alpha must be finite; got {val!r}.")
    return val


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
        if isinstance(val, (QuantizedWeightSpec, QuantizedWeight)):
            raise ValueError(
                f"Additive adapter entry {key!r} cannot be quantized; pass quantized weights via values=."
            )
        if not isinstance(val, (FileTensor, torch.Tensor)):
            raise TypeError(
                f"Adapter delta {key!r} must be a Tensor or FileTensor; got {type(val).__name__}."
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
            value_map[key] = QuantizedWeightSpec.from_weight(val)
        elif isinstance(val, (FileTensor, QuantizedWeightSpec, torch.Tensor)):
            value_map[key] = val
        else:
            raise TypeError(
                f"Adapter value {key!r} must be a Tensor, FileTensor, or QuantizedWeightSpec; "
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
