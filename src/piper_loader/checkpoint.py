"""Handle-free `.safetensors` checkpoint indexing, slicing, reshape, and quantized descriptors."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import torch
from piper_kernels.weights import (
    ConcatSlotSpan,
    GatherSlotSpan,
    QuantizedWeight,
    SliceSpan,
    SlotSpan,
    StoragePlan,
    StridedSlotSpan,
    WeightMetadataSpec,
    decode_weight_metadata,
    encode_weight_metadata,
)

from . import _safetensors
from ._packing import require_int as _require_int
from ._packing import require_nonneg_int as _require_nonneg_int
from ._safetensors import (
    FileTensor,
    SafetensorsIndex,
    WeightSource,
)
from ._safetensors import normalize_dim as _normalize_dim
from ._safetensors import read_bounded_cpu_slot as _read_bounded_cpu_slot
from ._safetensors import resolve_split_sizes as _resolve_split_sizes
from ._safetensors import validate_nonempty_seq as _validate_nonempty_seq

_MAX_CPU_VALIDATED_SLOT_BYTES: int = _safetensors.MAX_CPU_VALIDATED_SLOT_BYTES

PIPER_QUANT_METADATA_KEY: str = "piper_quantization"
PIPER_QUANT_FORMAT_VERSION: int = 3
_MAX_QUANT_METADATA_BYTES: int = 16 * 1024 * 1024
_PIPER_QUANT_ROOT_KEYS: frozenset[str] = frozenset({"format_version", "weights"})


def _apply_tensor_span(
    src: torch.Tensor,
    span: SlotSpan | StridedSlotSpan | GatherSlotSpan,
) -> torch.Tensor:
    flat = src.detach().contiguous().reshape(-1)
    if isinstance(span, SlotSpan):
        return flat[span.offset : span.offset + math.prod(span.shape)].reshape(span.shape).clone()
    if isinstance(span, StridedSlotSpan):
        if span.num_chunks == 0 or span.chunk == 0:
            return flat.new_empty(span.shape)
        view = torch.as_strided(
            flat,
            (span.num_chunks, span.chunk),
            (span.stride, 1),
            storage_offset=flat.storage_offset() + span.offset,
        )
        return view.clone(memory_format=torch.contiguous_format).reshape(span.shape)
    offs: list[int] = span.offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    lens: list[int] = span.lengths.detach().to(device="cpu", dtype=torch.int64).tolist()
    pieces = [flat[o : o + ln] for o, ln in zip(offs, lens, strict=True) if ln > 0]
    return (torch.cat(pieces, dim=0) if pieces else flat.new_empty((0,))).reshape(span.shape)


def _apply_slot_span(src: WeightSource, span: SliceSpan) -> WeightSource:
    """Apply a `piper_kernels.weights` slice plan span to a `FileTensor` or CPU `Tensor`."""
    if span is None:
        return src
    if not isinstance(span, (SlotSpan, StridedSlotSpan, GatherSlotSpan)):
        raise TypeError(f"Unsupported slice span type: {type(span).__name__}.")
    if not isinstance(src, FileTensor):
        return _apply_tensor_span(src, span)
    if isinstance(span, SlotSpan):
        raw = src._raw.slice_contiguous_elems(span.offset, list(span.shape))
    elif isinstance(span, StridedSlotSpan):
        raw = src._raw.slice_strided_elems(
            span.offset, span.chunk, span.stride, span.num_chunks, list(span.shape)
        )
    else:
        offs: list[int] = span.offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
        lens: list[int] = span.lengths.detach().to(device="cpu", dtype=torch.int64).tolist()
        raw = src._raw.slice_gather_elems(offs, lens, list(span.shape))
    return FileTensor._create(raw)


def _concat_weight_sources(parts: Sequence[WeightSource], *, shape: tuple[int, ...]) -> WeightSource:
    """Concatenate slot sources along `dim=0` (zero-I/O when all parts are `FileTensor`s)."""
    if all(isinstance(p, FileTensor) for p in parts):
        file_parts = [p for p in parts if isinstance(p, FileTensor)]
        return FileTensor.cat(file_parts, dim=0).reshape(shape)
    cpu_parts = [
        p.read_cpu() if isinstance(p, FileTensor) else p.detach().to("cpu").contiguous()
        for p in parts
    ]
    return (
        cpu_parts[0].clone(memory_format=torch.contiguous_format)
        if len(cpu_parts) == 1
        else torch.cat(cpu_parts, dim=0)
    ).reshape(shape)


def _source_cache_key(src: WeightSource) -> object:
    if isinstance(src, FileTensor):
        return ("file", src._identity_key(), src.shape, src.dtype)
    if src.device.type != "meta" and src.numel() > 0:
        return ("tensor", src.device, int(src.data_ptr()), tuple(src.shape), src.dtype)
    return ("tensor", id(src))


@dataclass(frozen=True)
class QuantizedWeightSpec:
    """Handle-free quantized weight descriptor bridging to `piper_kernels.weights.QuantizedWeight`."""

    weight_type: type[QuantizedWeight]
    storage: Mapping[str, WeightSource]
    metadata: Mapping[str, object]
    active_type: type[torch.Tensor] | None = None

    def _resolve_logical_meta(self) -> tuple[tuple[int, ...], torch.dtype]:
        shell = self.to_meta()
        return (tuple(int(d) for d in shell.shape), shell.dtype)

    @classmethod
    def from_weight(
        cls,
        weight: QuantizedWeight,
        *,
        active_type: type[torch.Tensor] | None = None,
    ) -> QuantizedWeightSpec:
        """Build a :class:`QuantizedWeightSpec` zero-copy around an in-memory :class:`QuantizedWeight`."""
        if not isinstance(weight, QuantizedWeight):
            raise TypeError(f"weight must be a QuantizedWeight; got {type(weight).__name__}.")
        storage, metadata = weight.as_storage()
        return cls(
            weight_type=type(weight),
            storage=storage,
            metadata=dict(metadata),
            active_type=active_type,
        )

    @property
    def shape(self) -> tuple[int, ...]:
        """Logical unpacked weight shape resolved without reading file payloads."""
        return self._resolve_logical_meta()[0]

    @property
    def dtype(self) -> torch.dtype:
        """Logical compute dtype resolved without reading file payloads."""
        return self._resolve_logical_meta()[1]

    @property
    def ndim(self) -> int:
        """Number of dimensions of the logical unpacked weight."""
        return len(self.shape)

    def numel(self) -> int:
        """Total logical elements of the unpacked weight."""
        return math.prod(self.shape)

    @property
    def resolved_active_type(self) -> type[torch.Tensor]:
        return self.weight_type if self.active_type is None else self.active_type

    @property
    def needs_transcode(self) -> bool:
        return self.resolved_active_type is not self.weight_type

    def _to_meta_cached(self, shared: dict[object, torch.Tensor] | None = None) -> QuantizedWeight:
        with torch.inference_mode(False):
            meta_slots: dict[str, torch.Tensor] = {}
            for name, src in self.storage.items():
                if shared is None:
                    meta_slots[name] = torch.empty(tuple(src.shape), dtype=src.dtype, device="meta")
                else:
                    key = _source_cache_key(src)
                    buf = shared.get(key)
                    if buf is None:
                        buf = torch.empty(tuple(src.shape), dtype=src.dtype, device="meta")
                        shared[key] = buf
                    meta_slots[name] = buf
            return self.weight_type.from_storage(meta_slots, dict(self.metadata))

    def to_meta(self) -> QuantizedWeight:
        """Construct a zero-VRAM, zero-I/O ``meta`` :class:`QuantizedWeight` shell."""
        return self._to_meta_cached()

    def _read_cpu_slots(self) -> dict[str, torch.Tensor] | None:
        """Read only required `cpu_validated_slots` (e.g. variable-row Trellis `row_offsets`)."""
        req_slots = self.weight_type.cpu_validated_slots
        cpu_slots = {
            name: _read_bounded_cpu_slot(self.storage[name], name)
            for name in req_slots
            if name in self.storage
        }
        return cpu_slots or None

    def _validate_cpu_slots(
        self, cpu_slots: Mapping[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Validate required untrusted host metadata slots via an all-`meta` shell."""
        resolved = self._read_cpu_slots() if cpu_slots is None else dict(cpu_slots)
        if resolved:
            self.to_meta().validate_cpu_slots(resolved)
        return resolved or {}

    def read_cpu(self, *, max_bytes: int | None = None) -> QuantizedWeight:
        """Read all storage slots to CPU, validate CPU metadata slots, and wrap zero-copy."""
        limit = None if max_bytes is None else _require_nonneg_int(max_bytes, "max_bytes")
        total_bytes = sum(src.nbytes for src in self.storage.values())
        if limit is not None and total_bytes > limit:
            raise ValueError(
                f"{self.weight_type.__name__} storage byte size ({total_bytes}) exceeds "
                f"max_bytes limit ({limit})."
            )
        with torch.inference_mode(False):
            cpu_slots = self._validate_cpu_slots()
            bufs: dict[str, torch.Tensor] = {}
            for name, src in self.storage.items():
                if name in cpu_slots:
                    bufs[name] = cpu_slots[name]
                elif isinstance(src, FileTensor):
                    bufs[name] = src.read_cpu(max_bytes=limit)
                else:
                    detached = src.detach()
                    bufs[name] = (
                        detached
                        if detached.device.type == "cpu" and detached.is_contiguous()
                        else detached.to("cpu").contiguous()
                    )
            return self.weight_type.from_storage(bufs, dict(self.metadata))

    @classmethod
    def _materialize_plan(
        cls,
        specs: Sequence[QuantizedWeightSpec],
        plan: StoragePlan,
        *,
        active_type: type[torch.Tensor] | None,
    ) -> QuantizedWeightSpec:
        with torch.inference_mode(False):
            new_storage: dict[str, WeightSource] = {}
            wname = specs[0].weight_type.__name__
            for name, slot_spec in plan.slots.items():
                if isinstance(slot_spec, torch.Tensor):
                    new_storage[name] = slot_spec
                elif isinstance(slot_spec, ConcatSlotSpan):
                    parts: list[WeightSource] = []
                    for idx, span in slot_spec.parts:
                        if name not in specs[idx].storage:
                            raise RuntimeError(
                                f"{wname} storage plan referenced unknown slot {name!r} on input {idx}."
                            )
                        parts.append(_apply_slot_span(specs[idx].storage[name], span))
                    new_storage[name] = _concat_weight_sources(parts, shape=slot_spec.shape)
                else:
                    if name not in specs[0].storage:
                        raise RuntimeError(
                            f"{wname} storage plan referenced unknown slot {name!r}."
                        )
                    new_storage[name] = _apply_slot_span(specs[0].storage[name], slot_spec)
            # Keep all in-memory tensor slots on a consistent device (never mix CPU + CUDA).
            if any(
                isinstance(v, torch.Tensor) and v.device.type == "cpu"
                for v in new_storage.values()
            ):
                for name, val in new_storage.items():
                    if isinstance(val, torch.Tensor) and val.device.type != "cpu":
                        new_storage[name] = val.detach().to("cpu").contiguous()
            return cls(
                weight_type=specs[0].weight_type,
                storage=new_storage,
                metadata=dict(plan.metadata),
                active_type=active_type,
            )

    def _apply_slice_plan(
        self,
        shell: QuantizedWeight,
        cpu_slots: dict[str, torch.Tensor] | None,
        norm_dim: int,
        start: int,
        length: int,
    ) -> QuantizedWeightSpec:
        end = start + length
        if norm_dim == 0:
            plan = shell.row_slice_plan(start, end, cpu_slots=cpu_slots)
        elif norm_dim == 1:
            plan = shell.col_slice_plan(start, end, cpu_slots=cpu_slots)
        else:
            raise ValueError(f"QuantizedWeightSpec slicing only supports dim 0 or 1; got dim={norm_dim}.")
        return QuantizedWeightSpec._materialize_plan((self,), plan, active_type=self.active_type)

    def narrow(self, dim: int, start: int, length: int) -> QuantizedWeightSpec:
        """Format-agnostic row (`dim=0`) or column (`dim=1`) shard via `piper-kernels` slice plans."""
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim not in (0, 1):
            raise ValueError(f"QuantizedWeightSpec.narrow() only supports dim 0 or 1; got dim={dim}.")
        cpu_slots = self._read_cpu_slots()
        return self._apply_slice_plan(shell, cpu_slots, norm_dim, s, ln)

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[QuantizedWeightSpec, ...]:
        """Format-agnostic split along `dim=0` or `dim=1`, reading any CPU metadata slot once."""
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim not in (0, 1):
            raise ValueError(f"QuantizedWeightSpec.split() only supports dim 0 or 1; got dim={dim}.")
        dim_size = int(shell.shape[norm_dim])
        resolved = _resolve_split_sizes(sizes, dim_size)
        if sum(resolved) != dim_size:
            raise ValueError(
                f"split sizes sum ({sum(resolved)}) does not match dim {norm_dim} size ({dim_size})."
            )
        cpu_slots = self._read_cpu_slots()
        parts: list[QuantizedWeightSpec] = []
        cursor = 0
        for sz in resolved:
            parts.append(self._apply_slice_plan(shell, cpu_slots, norm_dim, cursor, sz))
            cursor += sz
        return tuple(parts)

    def unbind(self, dim: int = 0) -> tuple[QuantizedWeightSpec, ...]:
        """Format-agnostic zero-payload-I/O 3-D→2-D unbind along ``dim=0`` via ``slot_slice_plans``."""
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim != 0:
            raise ValueError(f"QuantizedWeightSpec.unbind() only supports dim=0; got dim={dim}.")
        if shell.ndim != 3:
            shell.slot_slice_plans()
        cpu_slots = self._read_cpu_slots()
        plans = shell.slot_slice_plans(cpu_slots=cpu_slots)
        return tuple(
            QuantizedWeightSpec._materialize_plan((self,), plan, active_type=self.active_type)
            for plan in plans
        )

    def align_storage_layout(self, target: QuantizedWeightSpec | QuantizedWeight) -> QuantizedWeightSpec:
        """Align storage layout to ``target`` with zero payload I/O (returns ``self`` if matching)."""
        if isinstance(target, QuantizedWeightSpec):
            target_meta = target.to_meta()
        elif isinstance(target, QuantizedWeight):
            target_meta = target
        else:
            raise TypeError(
                f"target must be a QuantizedWeightSpec or QuantizedWeight; got {type(target).__name__}."
            )
        with torch.inference_mode(False):
            plan = self.to_meta().align_storage_layout_plan(target_meta)
            if plan is None:
                return self
            return QuantizedWeightSpec._materialize_plan(
                (self,), plan, active_type=self.active_type
            )

    @classmethod
    def _merge_specs(
        cls,
        specs: Sequence[QuantizedWeightSpec],
        dim: int,
        *,
        stack: bool,
    ) -> QuantizedWeightSpec:
        op = "stack" if stack else "cat"
        _validate_nonempty_seq(
            specs,
            QuantizedWeightSpec,
            op=f"QuantizedWeightSpec.{op}",
            type_label="QuantizedWeightSpec",
        )
        d = _require_int(dim, "dim")
        active_type = specs[0].active_type
        for idx, sp in enumerate(specs[1:], start=1):
            if sp.active_type is not active_type:
                raise ValueError(
                    f"QuantizedWeightSpec.{op}() entry {idx} active_type {sp.active_type!r} "
                    f"!= entry 0 active_type {active_type!r}."
                )
        shared_meta: dict[object, torch.Tensor] = {}
        shells = [sp._to_meta_cached(shared_meta) for sp in specs]
        plan_fn = QuantizedWeight.stack_plan if stack else QuantizedWeight.cat_plan
        # Fail fast on obvious cross-format/rank mismatches before reading any CPU metadata slots.
        ndim0 = int(shells[0].ndim)
        invalid_rank = (
            any(int(sh.ndim) != 2 for sh in shells) or d not in (-3, 0)
            if stack
            else ndim0 not in (2, 3) or any(int(sh.ndim) != ndim0 for sh in shells[1:]) or d not in (-ndim0, 0)
        )
        if any(sp.weight_type is not specs[0].weight_type for sp in specs[1:]) or invalid_rank:
            plan_fn(shells, dim=d)
        with torch.inference_mode(False):
            cpu_slots = [sp._read_cpu_slots() for sp in specs]
            plan = plan_fn(shells, dim=d, cpu_slots=cpu_slots)
            return cls._materialize_plan(specs, plan, active_type=active_type)

    @classmethod
    def cat(cls, specs: Sequence[QuantizedWeightSpec], dim: int = 0) -> QuantizedWeightSpec:
        """Format-agnostic concatenation of 2-D or 3-D :class:`QuantizedWeightSpec`s along ``dim=0``.

        Zero-payload-I/O when all inputs are file-backed; mixed file/tensor inputs materialize
        their concatenated slot on CPU.
        """
        return cls._merge_specs(specs, dim, stack=False)

    @classmethod
    def stack(cls, specs: Sequence[QuantizedWeightSpec], dim: int = 0) -> QuantizedWeightSpec:
        """Format-agnostic stacking of 2-D :class:`QuantizedWeightSpec`s into 3-D along ``dim=0``.

        Zero-payload-I/O when all inputs are file-backed; covers both multi-expert stacking and
        1-slot 2-D→3-D promotion (`QuantizedWeightSpec.stack([spec])`).
        """
        return cls._merge_specs(specs, dim, stack=True)


CheckpointValue = WeightSource | QuantizedWeightSpec


def _merge_checkpoint_values(
    values: Sequence[CheckpointValue],
    dim: int,
    *,
    stack: bool,
) -> CheckpointValue:
    op = "stack_checkpoint_values" if stack else "cat_checkpoint_values"
    _validate_nonempty_seq(
        values,
        (FileTensor, QuantizedWeightSpec, torch.Tensor),
        op=op,
        type_label="CheckpointValue",
        entry_label="Tensor, FileTensor, or QuantizedWeightSpec",
    )
    d = _require_int(dim, "dim")
    has_quant = any(isinstance(v, (QuantizedWeightSpec, QuantizedWeight)) for v in values)
    if has_quant:
        if not all(isinstance(v, (QuantizedWeightSpec, QuantizedWeight)) for v in values):
            raise TypeError(f"{op}() cannot mix quantized and dense checkpoint values.")
        if all(isinstance(v, QuantizedWeight) for v in values):
            q_weights = tuple(v for v in values if isinstance(v, QuantizedWeight))
            with torch.inference_mode(False):
                return torch.stack(q_weights, dim=d) if stack else torch.cat(q_weights, dim=d)
        q_specs = [
            v if isinstance(v, QuantizedWeightSpec) else QuantizedWeightSpec.from_weight(v)
            for v in values
            if isinstance(v, (QuantizedWeightSpec, QuantizedWeight))
        ]
        return QuantizedWeightSpec.stack(q_specs, dim=d) if stack else QuantizedWeightSpec.cat(q_specs, dim=d)

    if all(isinstance(v, FileTensor) for v in values):
        f_slices = [v for v in values if isinstance(v, FileTensor)]
        return FileTensor.stack(f_slices, dim=d) if stack else FileTensor.cat(f_slices, dim=d)

    with torch.inference_mode(False):
        tensors = [
            v.read_cpu() if isinstance(v, FileTensor) else v
            for v in values
            if isinstance(v, (FileTensor, torch.Tensor))
        ]
        if any(isinstance(v, FileTensor) for v in values):
            tensors = [t.detach().to("cpu").contiguous() for t in tensors]
        return torch.stack(tensors, dim=d) if stack else torch.cat(tensors, dim=d)


def cat_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic concatenation across :class:`FileTensor`, :class:`QuantizedWeightSpec`, and `Tensor`."""
    return _merge_checkpoint_values(values, dim, stack=False)


def stack_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic stacking across :class:`FileTensor`, :class:`QuantizedWeightSpec`, and `Tensor`."""
    return _merge_checkpoint_values(values, dim, stack=True)


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r} in {PIPER_QUANT_METADATA_KEY!r} metadata.")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant {token!r} in {PIPER_QUANT_METADATA_KEY!r} metadata.")


def decode_checkpoint_quantization(raw: str) -> dict[str, WeightMetadataSpec]:
    """Strictly decode a `piper_quantization` v3 JSON string via `piper-kernels`."""
    if not isinstance(raw, str):
        raise TypeError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata must be a str; got {type(raw).__name__}."
        )
    if len(raw) > _MAX_QUANT_METADATA_BYTES or len(raw.encode("utf-8")) > _MAX_QUANT_METADATA_BYTES:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds {_MAX_QUANT_METADATA_BYTES}-byte limit."
        )
    try:
        doc = json.loads(
            raw,
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Invalid {PIPER_QUANT_METADATA_KEY!r} JSON document: {exc}") from exc

    if not isinstance(doc, dict):
        raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} document must be a JSON object.")
    if doc.keys() != _PIPER_QUANT_ROOT_KEYS:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} document must contain only "
            f"{sorted(_PIPER_QUANT_ROOT_KEYS)}; got {sorted(doc.keys())}."
        )
    version = doc["format_version"]
    if type(version) is not int or version != PIPER_QUANT_FORMAT_VERSION:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} document must declare "
            f"format_version={PIPER_QUANT_FORMAT_VERSION}; got {version!r}."
        )
    weights = doc["weights"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} document must declare non-empty 'weights'.")

    decoded: dict[str, WeightMetadataSpec] = {}
    for key, leaf in weights.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} weight keys must be non-empty strings.")
        try:
            decoded[key] = decode_weight_metadata(leaf)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid quantization metadata for {key!r}: {exc}") from exc
    return decoded


def encode_checkpoint_quantization(
    weights: Mapping[str, QuantizedWeight | WeightMetadataSpec],
) -> str:
    """Encode a deterministic `piper_quantization` v3 JSON envelope via `piper-kernels`."""
    if not weights:
        raise ValueError("encode_checkpoint_quantization() requires at least one quantized weight.")
    for key in weights:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} weight keys must be non-empty strings.")
    encoded_leaves = {key: encode_weight_metadata(weights[key]) for key in sorted(weights)}
    encoded = json.dumps(
        {
            "format_version": PIPER_QUANT_FORMAT_VERSION,
            "weights": encoded_leaves,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if (
        len(encoded) > _MAX_QUANT_METADATA_BYTES
        or len(encoded.encode("utf-8")) > _MAX_QUANT_METADATA_BYTES
    ):
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds {_MAX_QUANT_METADATA_BYTES}-byte limit; "
            "export per-shard headers for very large checkpoints."
        )
    return encoded


def _merge_shard_quantization(index: SafetensorsIndex) -> dict[str, WeightMetadataSpec]:
    """Decode and consistency-check `piper_quantization` across all shards of `index`."""
    merged: dict[str, WeightMetadataSpec] = {}
    seen_raw: set[str] = set()
    for shard_path, shard_meta in index.shard_metadata().items():
        raw = shard_meta.get(PIPER_QUANT_METADATA_KEY)
        if raw is None or raw in seen_raw:
            continue
        shard_specs = decode_checkpoint_quantization(raw)
        seen_raw.add(raw)
        for key, spec in shard_specs.items():
            existing = merged.get(key)
            if existing is not None and existing != spec:
                raise ValueError(
                    f"Conflicting {PIPER_QUANT_METADATA_KEY!r} metadata for {key!r} "
                    f"in shard {shard_path.name!r}: {spec!r} != {existing!r}."
                )
            merged[key] = spec
    return merged


def _extract_weight_storage(
    key: str,
    meta_spec: WeightMetadataSpec,
    state: Mapping[str, CheckpointValue],
    consumed: set[str],
) -> QuantizedWeightSpec:
    if key in state:
        raise ValueError(
            f"Quantized weight {key!r} collides with an existing tensor key in checkpoint."
        )
    required = meta_spec.required_slots
    missing = [slot for slot in required if f"{key}.{slot}" not in state]
    if missing:
        raise ValueError(f"Quantized weight {key!r} missing required storage slot(s): {missing}.")

    storage: dict[str, WeightSource] = {}
    for slot in (*required, *meta_spec.optional_slots):
        flat_key = f"{key}.{slot}"
        if flat_key not in state:
            continue
        if flat_key in consumed:
            raise ValueError(
                f"Storage slot {flat_key!r} is claimed by multiple quantized weights."
            )
        val = state[flat_key]
        if isinstance(val, (QuantizedWeightSpec, QuantizedWeight)):
            raise TypeError(
                f"Storage slot {flat_key!r} for quantized weight {key!r} must be a raw tensor or FileTensor."
            )
        consumed.add(flat_key)
        storage[slot] = val

    qspec = QuantizedWeightSpec(
        weight_type=meta_spec.weight_type,
        storage=storage,
        metadata=meta_spec.metadata,
    )
    # Zero-I/O structural validation (shapes, dtypes, alignment, metadata) on `meta`.
    qspec._resolve_logical_meta()
    return qspec


def fold_quantized_checkpoint(
    state: Mapping[str, CheckpointValue],
    quantized: Mapping[str, WeightMetadataSpec],
) -> dict[str, CheckpointValue]:
    """Fold `f"{key}.{slot}"` storage entries into format-agnostic :class:`QuantizedWeightSpec`s."""
    if not quantized:
        return dict(state)
    consumed: set[str] = set()
    folded_specs = {
        key: _extract_weight_storage(key, meta_spec, state, consumed)
        for key, meta_spec in quantized.items()
    }
    result: dict[str, CheckpointValue] = {
        k: v for k, v in state.items() if k not in consumed
    }
    result.update(folded_specs)
    return result


def open_checkpoint(
    source: str | Path | SafetensorsIndex,
    *,
    allow_external_symlinks: bool = True,
) -> dict[str, CheckpointValue]:
    """Open a `.safetensors` or sharded index checkpoint and fold Piper v3 quantized weights.

    Performs zero payload disk I/O: unquantized tensors are returned as
    :class:`FileTensor` handles and quantized weights declared in
    ``__metadata__["piper_quantization"]`` (``format_version=3``) are validated
    across all shards and folded into :class:`QuantizedWeightSpec` descriptors.
    """
    index = (
        source
        if isinstance(source, SafetensorsIndex)
        else SafetensorsIndex.open(source, allow_external_symlinks=allow_external_symlinks)
    )
    raw_state: dict[str, CheckpointValue] = {key: index[key] for key in index}
    quantized = _merge_shard_quantization(index)
    return fold_quantized_checkpoint(raw_state, quantized)


def unfold_quantized_checkpoint(
    state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Flatten `QuantizedWeight` entries to `f"{key}.{slot}"` tensors + Piper v3 header metadata.

    Returns ``(flat_tensors, metadata)`` ready to pass directly to a single-file
    or per-shard ``safetensors`` writer. When ``state`` contains no
    ``QuantizedWeight`` instances, ``metadata`` is empty.
    """
    flat_tensors: dict[str, torch.Tensor] = {}
    quantized: dict[str, QuantizedWeight] = {}
    reserved: set[str] = set()

    for key, value in state.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Checkpoint tensor keys must be non-empty strings.")
        if isinstance(value, QuantizedWeight):
            storage, _ = value.as_storage()
            opt_slots = type(value).optional_tensor_data_names
            claimed = {
                key,
                *(f"{key}.{slot}" for slot in storage),
                *(f"{key}.{slot}" for slot in opt_slots),
            }
            if conflict := claimed & reserved:
                raise ValueError(f"Export key collision on {sorted(conflict)[0]!r}.")
            reserved.update(claimed)
            quantized[key] = value
            for slot, tensor in storage.items():
                flat_tensors[f"{key}.{slot}"] = tensor
        elif isinstance(value, torch.Tensor):
            if key in reserved:
                raise ValueError(f"Export key collision on {key!r}.")
            reserved.add(key)
            flat_tensors[key] = value
        else:
            raise TypeError(
                f"Checkpoint entry {key!r} must be a torch.Tensor or QuantizedWeight; "
                f"got {type(value).__name__}."
            )

    if not quantized:
        return flat_tensors, {}
    return flat_tensors, {PIPER_QUANT_METADATA_KEY: encode_checkpoint_quantization(quantized)}
