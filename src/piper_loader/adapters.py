"""Online adapter / LoRA hot-swapping: multi-LoRA, per-path strengths, meta, broadcast, quantized."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.weights import QuantizedWeight, WeightCapabilities

from .checkpoint import CheckpointValue, FileSlice, QuantizedSpec, WeightSource
from .host_store import HostStore, TicketRing
from .quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    register_quantized,
    transcode_staged_on_stream,
    validate_cpu_slots_if_required,
)

StageBatchFn = Callable[[Sequence[int], Sequence[int], int], None]

AdapterStrength = float | Mapping[str, float]

_ADAPTER_UID_COUNTER = itertools.count(1)

_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"
_ALPHA_SUFFIX = ".alpha"


@dataclass(frozen=True, slots=True)
class LoRAPair:
    lora_a: WeightSource
    lora_b: WeightSource
    scale: float


@dataclass(frozen=True, slots=True)
class TargetContribution:
    lora: LoRAPair | None = None
    dense: CheckpointValue | None = None


def _validate_strength_value(val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Adapter strength must be a finite real number; got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Adapter strength must be finite; got {val!r}.")
    return fval


def _validate_strength_path(path: str) -> None:
    if path == "":
        return
    segments = path.split(".")
    if any(not seg or seg.strip() != seg for seg in segments):
        raise ValueError(f"Invalid adapter strength path: {path!r}")


def resolve_path_strength(param_name: str, strength: AdapterStrength) -> float:
    """Resolve effective strength for `param_name` via longest `.`-segment prefix match."""
    if not isinstance(strength, Mapping):
        return _validate_strength_value(strength)
    best_len = -1
    best_val = 0.0
    for prefix, raw_val in strength.items():
        _validate_strength_path(prefix)
        fval = _validate_strength_value(raw_val)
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


class Adapter:
    """Immutable reusable host adapter (LoRA pairs, full-rank deltas, or quantized `meta` weights)."""

    _uid: int
    _targets: dict[str, TargetContribution]
    allow_partial_targets: bool
    name: str

    def __init__(self) -> None:
        raise TypeError("Construct Adapter via Adapter.from_state_dict()")

    @classmethod
    def _create(
        cls,
        targets: Mapping[str, TargetContribution],
        *,
        allow_partial_targets: bool = False,
        name: str = "",
    ) -> Adapter:
        inst = object.__new__(cls)
        inst._uid = next(_ADAPTER_UID_COUNTER)
        inst._targets = dict(targets)
        inst.allow_partial_targets = allow_partial_targets
        inst.name = name
        return inst

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, CheckpointValue],
        *,
        allow_partial_targets: bool = False,
        name: str = "",
    ) -> Adapter:
        """Parse and validate a remapped adapter state dict without reading file payloads."""
        lora_a_map: dict[str, WeightSource] = {}
        lora_b_map: dict[str, WeightSource] = {}
        alpha_map: dict[str, WeightSource] = {}
        dense_map: dict[str, CheckpointValue] = {}

        for key, val in state_dict.items():
            if key.endswith(_LORA_A_SUFFIX):
                if isinstance(val, QuantizedSpec):
                    raise ValueError(f"LoRA factor {key!r} cannot be quantized.")
                lora_a_map[key[: -len(_LORA_A_SUFFIX)] + ".weight"] = val
            elif key.endswith(_LORA_B_SUFFIX):
                if isinstance(val, QuantizedSpec):
                    raise ValueError(f"LoRA factor {key!r} cannot be quantized.")
                lora_b_map[key[: -len(_LORA_B_SUFFIX)] + ".weight"] = val
            elif key.endswith(_ALPHA_SUFFIX):
                if isinstance(val, QuantizedSpec):
                    raise ValueError(f"LoRA alpha {key!r} cannot be quantized.")
                alpha_map[key[: -len(_ALPHA_SUFFIX)] + ".weight"] = val
            else:
                dense_map[key] = val

        all_lora_targets = set(lora_a_map) | set(lora_b_map) | set(alpha_map)
        targets: dict[str, TargetContribution] = {}

        for target_name in sorted(all_lora_targets | set(dense_map)):
            lora_pair: LoRAPair | None = None
            if target_name in all_lora_targets:
                a = lora_a_map.get(target_name)
                b = lora_b_map.get(target_name)
                if a is None or b is None:
                    raise ValueError(
                        f"Incomplete LoRA pair for {target_name!r}: requires both lora_A and lora_B."
                    )
                sa = tuple(a.shape)
                sb = tuple(b.shape)
                if len(sa) != 2 or len(sb) != 2 or sa[0] != sb[1] or sa[0] == 0:
                    raise ValueError(
                        f"Incompatible LoRA shapes for {target_name!r}: A={sa}, B={sb}."
                    )
                rank = sa[0]
                scale = (
                    _read_scalar_float(alpha_map[target_name]) / rank
                    if target_name in alpha_map
                    else 1.0
                )
                lora_pair = LoRAPair(lora_a=a, lora_b=b, scale=scale)
            targets[target_name] = TargetContribution(
                lora=lora_pair,
                dense=dense_map.get(target_name),
            )
        return cls._create(targets, allow_partial_targets=allow_partial_targets, name=name)


@dataclass(frozen=True, slots=True)
class PlannedTerm:
    strength: float
    lora: LoRAPair | None
    dense: CheckpointValue | None
    registered_dense: RegisteredQuantized | None = None


@dataclass(frozen=True, slots=True)
class AdapterPlan:
    """Resolved per-parameter adapter schedule with deterministic `adapter_epoch`."""

    epoch: int
    per_param: Mapping[str, tuple[PlannedTerm, ...]]
    owned_mem_wids: tuple[int, ...] = ()

    @property
    def affected_params(self) -> frozenset[str]:
        return frozenset(self.per_param.keys())


def prepare_adapter_plan(plan: AdapterPlan, host: HostStore) -> AdapterPlan:
    """Pre-register and CPU-validate quantized adapter specs once at a step boundary."""
    if not plan.per_param:
        return plan
    new_per_param: dict[str, tuple[PlannedTerm, ...]] = {}
    owned_wids: list[int] = list(plan.owned_mem_wids)
    newly_registered: list[int] = []
    changed = False
    try:
        for param_name, terms in plan.per_param.items():
            if (
                len(terms) == 1
                and terms[0].lora is None
                and isinstance(terms[0].dense, QuantizedSpec)
                and terms[0].registered_dense is None
            ):
                if terms[0].strength != 1.0:
                    raise ValueError("Quantized meta materialization requires strength == 1.0.")
                reg = register_quantized(host, terms[0].dense)
                newly_registered.extend(reg.owned_mem_weight_ids)
                validate_cpu_slots_if_required(host, reg)
                owned_wids.extend(reg.owned_mem_weight_ids)
                new_per_param[param_name] = (
                    PlannedTerm(
                        strength=terms[0].strength,
                        lora=None,
                        dense=terms[0].dense,
                        registered_dense=reg,
                    ),
                )
                changed = True
            else:
                new_per_param[param_name] = terms
    except BaseException:
        for wid in newly_registered:
            with contextlib.suppress(BaseException):
                host.unregister(wid)
        raise
    if not changed:
        return plan
    return AdapterPlan(
        epoch=plan.epoch,
        per_param=new_per_param,
        owned_mem_wids=tuple(owned_wids),
    )


def release_adapter_plan(plan: AdapterPlan, host: HostStore) -> None:
    """Unregister private CPU weight IDs owned by `plan` from `host`."""
    first_err: BaseException | None = None
    for wid in plan.owned_mem_wids:
        try:
            host.unregister(wid)
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def build_adapter_plan(
    adapters: Sequence[Adapter],
    strengths: Sequence[AdapterStrength] | None,
    *,
    known_params: frozenset[str],
    aliases: Mapping[str, str] | None = None,
    unsupported_params: Mapping[str, str] | None = None,
) -> AdapterPlan:
    """Validate and resolve ordered adapter contributions into a deterministic :class:`AdapterPlan`."""
    resolved_strengths: Sequence[AdapterStrength] = (
        tuple(1.0 for _ in adapters) if strengths is None else strengths
    )
    if len(resolved_strengths) != len(adapters):
        raise ValueError("strengths length must match adapters length.")

    per_param: dict[str, list[PlannedTerm]] = {}
    hasher = hashlib.blake2b(digest_size=8)

    for idx, (adapter, strength) in enumerate(zip(adapters, resolved_strengths, strict=True)):
        hasher.update(f"a:{idx}:{adapter._uid}:".encode())
        for param_name, contrib in sorted(adapter._targets.items()):
            eff = resolve_path_strength(param_name, strength)
            if eff == 0.0:
                continue
            canonical = aliases.get(param_name, param_name) if aliases else param_name
            unsupported_kind = unsupported_params.get(canonical) if unsupported_params else None
            if unsupported_kind is not None or canonical not in known_params:
                if adapter.allow_partial_targets:
                    continue
                if unsupported_kind is not None:
                    raise ValueError(
                        f"Cannot apply adapter to {unsupported_kind} parameter {param_name!r}."
                    )
                raise KeyError(f"Adapter target {param_name!r} does not exist in model.")
            per_param.setdefault(canonical, []).append(
                PlannedTerm(strength=eff, lora=contrib.lora, dense=contrib.dense)
            )
            hasher.update(f"{param_name}->{canonical}={eff:.12g};".encode())

    epoch = 0 if not per_param else (int.from_bytes(hasher.digest(), "little") or 1)
    return AdapterPlan(
        epoch=epoch,
        per_param={k: tuple(v) for k, v in per_param.items()},
    )


def _load_source_to_device(
    src: WeightSource,
    device: torch.device,
    dtype: torch.dtype,
    *,
    host: HostStore | None = None,
    tickets: TicketRing | None = None,
    stream: int = 0,
    stage_fn: StageBatchFn | None = None,
) -> torch.Tensor:
    if host is not None and (stage_fn is not None or tickets is not None):
        shape = tuple(src.shape)
        src_dtype = src.dtype
        wid = host.register_cached(src)
        with torch.inference_mode(False):
            buf = torch.empty(shape, dtype=src_dtype, device=device)
        if stage_fn is not None:
            stage_fn((wid,), (int(buf.data_ptr()),), stream)
        else:
            assert tickets is not None
            host.transfer_to_gpu(wid, buf, stream=stream, tickets=tickets, cache_in_ram=True)
        return buf if buf.dtype is dtype else buf.to(dtype=dtype)
    cpu = src.read_cpu() if isinstance(src, FileSlice) else src.detach()
    return cpu.to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))


def _check_broadcast_no_expand(update_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> None:
    bcast = tuple(torch.broadcast_shapes(update_shape, target_shape))
    if bcast != target_shape:
        raise ValueError(
            f"Adapter update shape {update_shape} would expand target shape {target_shape}."
        )


def apply_terms_in_place(
    target: torch.Tensor,
    terms: Sequence[PlannedTerm],
    *,
    is_meta_target: bool = False,
    host: HostStore | None = None,
    tickets: TicketRing | None = None,
    stream: int = 0,
    device: torch.device | None = None,
    stage_fn: StageBatchFn | None = None,
) -> torch.Tensor:
    """Apply ordered LoRA / dense / broadcast / quantized terms in place onto `target`.

    Routes adapter sources through `HostStore` (via `stage_fn` when capturing a
    CUDA/HIP Graph, or pinned slabs via `tickets` otherwise). Returns the resulting
    active tensor (may allocate a concrete tensor when `is_meta_target=True`).
    """
    if not terms:
        return target

    # Optional `meta` parameter materialization must run before capability dispatch
    # so previously-materialized quantized slots cleanly re-materialize from scratch.
    if is_meta_target or target.device.type == "meta":
        eff_dev = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        return _materialize_meta_target(
            target,
            terms,
            device=eff_dev,
            host=host,
            tickets=tickets,
            stream=stream,
            stage_fn=stage_fn,
        )

    # Quantized `piper_kernels.weights.QuantizedWeight` targets.
    if isinstance(target, QuantizedWeight):
        return _apply_quantized_terms(
            target,
            terms,
            caps=target.capabilities,
            host=host,
            tickets=tickets,
            stream=stream,
            stage_fn=stage_fn,
        )

    if target.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"Plain float8 target ({target.dtype}) does not support additive merges.")

    eff_device = target.device
    dtype = target.dtype
    target_shape = tuple(target.shape)

    with torch.inference_mode(False), torch.no_grad():
        for term in terms:
            if term.lora is not None:
                a = _load_source_to_device(
                    term.lora.lora_a,
                    eff_device,
                    dtype,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                b = _load_source_to_device(
                    term.lora.lora_b,
                    eff_device,
                    dtype,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                scale = term.strength * term.lora.scale
                update_shape = (b.shape[0], a.shape[1])
                _check_broadcast_no_expand(update_shape, target_shape)
                if update_shape == target_shape and target.ndim == 2:
                    target.addmm_(b, a, alpha=scale)
                else:
                    delta = torch.mm(b, a).mul_(scale)
                    target.add_(delta)
            if term.dense is not None:
                if isinstance(term.dense, QuantizedSpec):
                    raise ValueError("Cannot add a quantized adapter entry onto a plain FP weight.")
                d = _load_source_to_device(
                    term.dense,
                    eff_device,
                    dtype,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                _check_broadcast_no_expand(tuple(d.shape), target_shape)
                target.add_(d, alpha=term.strength)
    return target


def _apply_quantized_terms(
    target: QuantizedWeight,
    terms: Sequence[PlannedTerm],
    *,
    caps: WeightCapabilities,
    host: HostStore | None,
    tickets: TicketRing | None,
    stream: int,
    stage_fn: StageBatchFn | None = None,
) -> torch.Tensor:
    device = target.device
    target_shape = tuple(target.shape)
    with torch.inference_mode(False), torch.no_grad():
        for term in terms:
            if term.lora is not None:
                if not caps.addmm_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support LoRA merge."
                    )
                a = _load_source_to_device(
                    term.lora.lora_a,
                    device,
                    torch.bfloat16,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                b = _load_source_to_device(
                    term.lora.lora_b,
                    device,
                    torch.bfloat16,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                if (b.shape[0], a.shape[1]) != target_shape:
                    raise ValueError(
                        f"Quantized LoRA shape {(b.shape[0], a.shape[1])} must exactly match {target_shape}."
                    )
                target.addmm_(b, a, alpha=term.strength * term.lora.scale)
            if term.dense is not None:
                if isinstance(term.dense, QuantizedSpec) or not caps.add_update:
                    raise ValueError(
                        f"Quantized weight {type(target).__name__} does not support dense merge."
                    )
                d = _load_source_to_device(
                    term.dense,
                    device,
                    torch.bfloat16,
                    host=host,
                    tickets=tickets,
                    stream=stream,
                    stage_fn=stage_fn,
                )
                if tuple(d.shape) != target_shape:
                    raise ValueError(
                        f"Quantized dense delta shape {tuple(d.shape)} must exactly match {target_shape}."
                    )
                target.add_(d, alpha=term.strength)
    return target


def _materialize_meta_target(
    template: torch.Tensor,
    terms: Sequence[PlannedTerm],
    *,
    device: torch.device,
    host: HostStore | None,
    tickets: TicketRing | None,
    stream: int,
    stage_fn: StageBatchFn | None = None,
) -> torch.Tensor:
    # Handle quantized adapter populating an optional meta parameter at strength == 1.0.
    if len(terms) == 1 and terms[0].lora is None and isinstance(terms[0].dense, QuantizedSpec):
        if terms[0].strength != 1.0:
            raise ValueError("Quantized meta materialization requires strength == 1.0.")
        spec = terms[0].dense
        if host is not None and (stage_fn is not None or tickets is not None):
            if terms[0].registered_dense is not None:
                reg = terms[0].registered_dense
            else:
                reg = register_quantized(host, spec)
                validate_cpu_slots_if_required(host, reg)
            raw_bufs, active = allocate_quantized_buffers(reg, device)
            if stage_fn is not None:
                stage_fn(
                    reg.slot_weight_ids,
                    [int(raw_bufs[name].data_ptr()) for name in reg.slot_names],
                    stream,
                )
            else:
                assert tickets is not None
                for name, wid in zip(reg.slot_names, reg.slot_weight_ids, strict=True):
                    host.transfer_to_gpu(
                        wid, raw_bufs[name], stream=stream, tickets=tickets, cache_in_ram=True
                    )
            transcode_staged_on_stream(reg, raw_bufs, active, host=host, validate_cpu=False)
            return active
        cpu_slots = spec._validate_cpu_slots()
        bufs = {
            k: (
                cpu_slots[k]
                if k in cpu_slots
                else (v.read_cpu() if isinstance(v, FileSlice) else v.detach().clone())
            ).to(device)
            for k, v in spec.storage.items()
        }
        return spec.wrapper_type.from_storage(bufs, dict(spec.metadata))

    with torch.inference_mode(False):
        out = torch.zeros(template.shape, dtype=template.dtype, device=device)
        return apply_terms_in_place(
            out,
            terms,
            is_meta_target=False,
            host=host,
            tickets=tickets,
            stream=stream,
            device=device,
            stage_fn=stage_fn,
        )
