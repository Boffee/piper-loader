"""Handle-free `.safetensors` checkpoint indexing, slicing, reshape, and quantized descriptors."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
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

from . import _core
from ._packing import require_int as _require_int
from ._packing import require_nonnegative_int as _require_nonnegative_int

# Upper bound for metadata-only `cpu_validated_slots` reads (e.g. variable-row
# Trellis `row_offsets`), large enough for >4M int32 rows while blocking OOM DoS.
_MAX_CPU_VALIDATED_FIELD_BYTES: int = 16 * 1024 * 1024

PIPER_QUANT_METADATA_KEY: str = "piper_quantization"
PIPER_QUANT_FORMAT_VERSION: int = 3
_MAX_QUANTIZATION_METADATA_BYTES: int = 16 * 1024 * 1024
_PIPER_QUANT_ROOT_KEYS: frozenset[str] = frozenset({"format_version", "weights"})

_DTYPE_BY_NAME: Mapping[str, torch.dtype] = MappingProxyType(
    {
        "bool": torch.bool,
        "uint8": torch.uint8,
        "int8": torch.int8,
        "uint16": torch.uint16,
        "int16": torch.int16,
        "uint32": torch.uint32,
        "int32": torch.int32,
        "uint64": torch.uint64,
        "int64": torch.int64,
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
)


def _resolve_torch_dtype(name: str) -> torch.dtype:
    """Resolve a canonical Rust `DType::to_torch_name()` into a `torch.dtype`."""
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError as error:
        raise ValueError(f"Unsupported torch dtype name: {name!r}") from error


def _normalize_dim(dim: int, ndim: int) -> int:
    normalized = _require_int(dim, "dim")
    if ndim == 0:
        raise ValueError("Cannot slice a 0-D scalar tensor.")
    if normalized < -ndim or normalized >= ndim:
        raise ValueError(
            f"Dimension out of range (expected to be in range of [-{ndim}, {ndim - 1}], got {normalized})."
        )
    return normalized + ndim if normalized < 0 else normalized


def _resolve_split_sizes(sizes: int | Sequence[int], dim_size: int) -> list[int]:
    if isinstance(sizes, int) and not isinstance(sizes, bool):
        if sizes <= 0:
            raise ValueError(f"split size must be > 0; got {sizes}.")
        if dim_size == 0:
            return [0]
        full, remaining = divmod(dim_size, sizes)
        return [sizes] * full + ([remaining] if remaining else [])
    if isinstance(sizes, Sequence) and not isinstance(sizes, (str, bytes)):
        return [_require_nonnegative_int(size, "split size") for size in sizes]
    raise TypeError(f"split sizes must be an int or sequence of ints; got {type(sizes).__name__}.")


def _validate_nonempty_sequence(
    values: object,
    expected_type: type | tuple[type, ...],
    *,
    operation: str,
    type_label: str,
    entry_label: str | None = None,
) -> None:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError(f"{operation}() expects a non-empty sequence of {type_label}.")
    resolved_label = type_label if entry_label is None else entry_label
    for index, entry in enumerate(values):
        if not isinstance(entry, expected_type):
            raise TypeError(
                f"{operation}() entry {index} must be a {resolved_label}; got {type(entry).__name__}."
            )


class FileTensor:
    """Self-contained, handle-free lazy tensor descriptor over one or more `.safetensors` files."""

    _raw: _core.FileTensor

    def __init__(self) -> None:
        raise TypeError("Obtain FileTensor from SafetensorsIndex or open_checkpoint()")

    @classmethod
    def _from_raw(cls, raw: _core.FileTensor) -> FileTensor:
        instance = object.__new__(cls)
        instance._raw = raw
        return instance

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FileTensor):
            return self._raw == other._raw
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._raw)

    def __repr__(self) -> str:
        return f"FileTensor(shape={self.shape}, dtype={self.dtype}, nbytes={self.nbytes})"

    def _get_identity_key(self) -> _core.FileTensorIdentity:
        return self._raw.identity

    @property
    def files(self) -> tuple[Path, ...]:
        """Unique backing checkpoint file paths referenced by this tensor in segment order."""
        return tuple(self._raw.files)

    @property
    def offset(self) -> int:
        return self._raw.offset

    @property
    def nbytes(self) -> int:
        return self._raw.nbytes

    @property
    def is_contiguous(self) -> bool:
        return self._raw.is_contiguous

    @property
    def dtype(self) -> torch.dtype:
        return _resolve_torch_dtype(self._raw.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._raw.shape)

    @property
    def ndim(self) -> int:
        return self._raw.ndim

    def numel(self) -> int:
        return self._raw.numel()

    @classmethod
    def cat(cls, tensors: Sequence[FileTensor], dim: int = 0) -> FileTensor:
        """Zero-read concatenation of :class:`FileTensor`s along ``dim=0`` (across shards/files)."""
        _validate_nonempty_sequence(
            tensors, FileTensor, operation="FileTensor.cat", type_label="FileTensor"
        )
        normalized_dim = _require_int(dim, "dim")
        return cls._from_raw(_core.FileTensor.cat([tensor._raw for tensor in tensors], normalized_dim))

    @classmethod
    def stack(cls, tensors: Sequence[FileTensor], dim: int = 0) -> FileTensor:
        """Zero-read stacking of matching :class:`FileTensor`s along a new leading ``dim=0``."""
        _validate_nonempty_sequence(
            tensors, FileTensor, operation="FileTensor.stack", type_label="FileTensor"
        )
        normalized_dim = _require_int(dim, "dim")
        return cls._from_raw(_core.FileTensor.stack([tensor._raw for tensor in tensors], normalized_dim))

    def reshape(self, *shape: int | Sequence[int]) -> FileTensor:
        """Metadata-only reshape preserving exact physical bytes (zero disk I/O).

        Accepts either ``tensor.reshape(a, b)`` or ``tensor.reshape((a, b))``,
        supporting at most one ``-1`` inferred dimension.
        """
        if not shape:
            raise TypeError("reshape() missing 1 required positional argument: 'shape'")
        if (
            len(shape) == 1
            and isinstance(shape[0], Sequence)
            and not isinstance(shape[0], (str, bytes))
        ):
            dims = [_require_int(dim, "shape dim") for dim in shape[0]]
        else:
            dims = [_require_int(dim, "shape dim") for dim in shape]
        return FileTensor._from_raw(self._raw.reshape(dims))

    def narrow(self, dim: int, start: int, length: int) -> FileTensor:
        """Zero-read slice along ``dim`` (supports ``dim=0``, ``dim=1``, and negative dims)."""
        normalized_dim = _require_int(dim, "dim")
        normalized_start = _require_nonnegative_int(start, "start")
        normalized_length = _require_nonnegative_int(length, "length")
        return FileTensor._from_raw(
            self._raw.narrow(normalized_dim, normalized_start, normalized_length)
        )

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[FileTensor, ...]:
        """Split along ``dim`` into :class:`FileTensor` parts (section sizes or chunk size)."""
        normalized_dim = _normalize_dim(dim, self.ndim)
        resolved = _resolve_split_sizes(sizes, self.shape[normalized_dim])
        return tuple(FileTensor._from_raw(part) for part in self._raw.split(resolved, normalized_dim))

    def unbind(self, dim: int = 0) -> tuple[FileTensor, ...]:
        """Zero-read unbind along ``dim`` (removes ``dim``, matching ``torch.Tensor.unbind``)."""
        normalized_dim = _require_int(dim, "dim")
        return tuple(FileTensor._from_raw(part) for part in self._raw.unbind(normalized_dim))

    def read_bytes(self, *, max_bytes: int | None = None) -> bytes:
        """Read exact raw bytes from disk, optionally enforcing a ``max_bytes`` ceiling."""
        limit = (
            None
            if max_bytes is None
            else min(_require_nonnegative_int(max_bytes, "max_bytes"), (1 << 64) - 1)
        )
        return self._raw.read_bytes(limit)

    def read_cpu(self, *, max_bytes: int | None = None) -> torch.Tensor:
        """Read exact bytes from disk directly into a fresh resizable CPU tensor."""
        limit = (
            None
            if max_bytes is None
            else min(_require_nonnegative_int(max_bytes, "max_bytes"), (1 << 64) - 1)
        )
        if limit is not None and self.nbytes > limit:
            raise ValueError(
                f"file tensor byte size ({self.nbytes}) exceeds max_bytes limit ({limit})"
            )
        with torch.inference_mode(False):
            output = torch.empty(self.shape, dtype=self.dtype, device="cpu")
        self._raw.read_into_pointer(int(output.data_ptr()), int(output.nbytes), limit)
        return output


class SafetensorsIndex:
    """Handle-free index over a `.safetensors` file or sharded `*.safetensors.index.json`."""

    _raw: _core.SafetensorsIndex

    def __init__(self) -> None:
        raise TypeError("Construct SafetensorsIndex via SafetensorsIndex.open()")

    @classmethod
    def _from_raw(cls, raw: _core.SafetensorsIndex) -> SafetensorsIndex:
        instance = object.__new__(cls)
        instance._raw = raw
        return instance

    @classmethod
    def open(cls, path: str | Path, *, allow_external_symlinks: bool = True) -> SafetensorsIndex:
        return cls._from_raw(_core.SafetensorsIndex.open(str(path), allow_external_symlinks))

    def __len__(self) -> int:
        return len(self._raw)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._raw.get(key) is not None

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw.keys())

    def keys(self) -> list[str]:
        return self._raw.keys()

    def values(self) -> list[FileTensor]:
        return [FileTensor._from_raw(raw) for _, raw in self._raw.collect_entries()]

    def items(self) -> list[tuple[str, FileTensor]]:
        return [(key, FileTensor._from_raw(raw)) for key, raw in self._raw.collect_entries()]

    @property
    def metadata(self) -> dict[str, str]:
        return self._raw.metadata

    @property
    def shard_metadata(self) -> dict[Path, dict[str, str]]:
        """Return per-shard ``__metadata__`` keyed by each shard's :class:`Path` in shard order."""
        return dict(self._raw.shard_metadata)

    def __getitem__(self, key: str) -> FileTensor:
        file_tensor = self._raw.get(key)
        if file_tensor is None:
            raise KeyError(key)
        return FileTensor._from_raw(file_tensor)

    def get(self, key: str) -> FileTensor | None:
        file_tensor = self._raw.get(key)
        return None if file_tensor is None else FileTensor._from_raw(file_tensor)


WeightSource = torch.Tensor | FileTensor


def _read_limited_cpu_field(
    source: WeightSource,
    label: str,
    *,
    require_frozen_cpu: bool = False,
) -> torch.Tensor:
    """Read a host metadata field enforcing `_MAX_CPU_VALIDATED_FIELD_BYTES`."""
    if source.nbytes > _MAX_CPU_VALIDATED_FIELD_BYTES:
        raise ValueError(
            f"Quantized metadata field {label!r} byte size ({source.nbytes}) exceeds "
            f"max_bytes limit ({_MAX_CPU_VALIDATED_FIELD_BYTES})."
        )
    if isinstance(source, FileTensor):
        return source.read_cpu(max_bytes=_MAX_CPU_VALIDATED_FIELD_BYTES)
    if require_frozen_cpu and (source.device.type != "cpu" or source.requires_grad):
        raise ValueError(f"Host tensor {label!r} must be a frozen CPU tensor.")
    return source.detach().to("cpu").contiguous()


def _apply_tensor_span(
    source: torch.Tensor,
    span: SlotSpan | StridedSlotSpan | GatherSlotSpan,
) -> torch.Tensor:
    flat = source.detach().contiguous().reshape(-1)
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
    offsets: list[int] = span.offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
    lengths: list[int] = span.lengths.detach().to(device="cpu", dtype=torch.int64).tolist()
    pieces = [
        flat[offset : offset + length]
        for offset, length in zip(offsets, lengths, strict=True)
        if length > 0
    ]
    return (torch.cat(pieces, dim=0) if pieces else flat.new_empty((0,))).reshape(span.shape)


def _apply_field_span(source: WeightSource, span: SliceSpan) -> WeightSource:
    """Apply a `piper_kernels.weights` slice plan span to a `FileTensor` or CPU `Tensor`."""
    if span is None:
        return source
    if not isinstance(span, (SlotSpan, StridedSlotSpan, GatherSlotSpan)):
        raise TypeError(f"Unsupported slice span type: {type(span).__name__}.")
    if not isinstance(source, FileTensor):
        return _apply_tensor_span(source, span)
    if isinstance(span, SlotSpan):
        raw = source._raw.slice_contiguous_elements(span.offset, list(span.shape))
    elif isinstance(span, StridedSlotSpan):
        raw = source._raw.slice_strided_elements(
            span.offset, span.chunk, span.stride, span.num_chunks, list(span.shape)
        )
    else:
        offsets: list[int] = span.offsets.detach().to(device="cpu", dtype=torch.int64).tolist()
        lengths: list[int] = span.lengths.detach().to(device="cpu", dtype=torch.int64).tolist()
        raw = source._raw.slice_gather_elements(offsets, lengths, list(span.shape))
    return FileTensor._from_raw(raw)


def _cat_weight_sources(
    parts: Sequence[WeightSource], *, shape: tuple[int, ...]
) -> WeightSource:
    """Concatenate slot sources along `dim=0` (zero-I/O when all parts are `FileTensor`s)."""
    if all(isinstance(part, FileTensor) for part in parts):
        file_parts = [part for part in parts if isinstance(part, FileTensor)]
        return FileTensor.cat(file_parts, dim=0).reshape(shape)
    cpu_parts = [
        part.read_cpu() if isinstance(part, FileTensor) else part.detach().to("cpu").contiguous()
        for part in parts
    ]
    return (
        cpu_parts[0].clone(memory_format=torch.contiguous_format)
        if len(cpu_parts) == 1
        else torch.cat(cpu_parts, dim=0)
    ).reshape(shape)


def _build_source_cache_key(source: WeightSource) -> object:
    if isinstance(source, FileTensor):
        return ("file", source._get_identity_key(), source.shape, source.dtype)
    if source.device.type != "meta" and source.numel() > 0:
        return ("tensor", source.device, int(source.data_ptr()), tuple(source.shape), source.dtype)
    return ("tensor", id(source))


@dataclass(frozen=True)
class QuantizedWeightSpec:
    """Handle-free quantized weight descriptor bridging to `piper_kernels.weights.QuantizedWeight`."""

    weight_type: type[QuantizedWeight]
    storage: Mapping[str, WeightSource]
    metadata: Mapping[str, object]
    active_type: type[torch.Tensor] | None = None

    @cached_property
    def _logical_meta(self) -> tuple[tuple[int, ...], torch.dtype]:
        shell = self.to_meta()
        return (tuple(int(dim) for dim in shell.shape), shell.dtype)

    def __post_init__(self) -> None:
        if not isinstance(self.storage, Mapping):
            raise TypeError(f"storage must be a Mapping; got {type(self.storage).__name__}.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"metadata must be a Mapping; got {type(self.metadata).__name__}.")
        self.__dict__["storage"] = MappingProxyType(dict(self.storage))
        self.__dict__["metadata"] = MappingProxyType(dict(self.metadata))
        # Single-boundary zero-I/O structural validation & logical metadata caching on `meta`.
        _ = self._logical_meta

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
        return self._logical_meta[0]

    @property
    def dtype(self) -> torch.dtype:
        """Logical compute dtype resolved without reading file payloads."""
        return self._logical_meta[1]

    @property
    def ndim(self) -> int:
        """Number of dimensions of the logical unpacked weight."""
        return len(self._logical_meta[0])

    @property
    def resolved_active_type(self) -> type[torch.Tensor]:
        """Target active tensor type (`weight_type` when `active_type` is `None`)."""
        return self.weight_type if self.active_type is None else self.active_type

    @property
    def needs_transcode(self) -> bool:
        """Whether this weight must transcode from `weight_type` into `resolved_active_type`."""
        return self.resolved_active_type is not self.weight_type

    def numel(self) -> int:
        """Total logical elements of the unpacked weight."""
        return math.prod(self._logical_meta[0])

    def _to_meta_cached(self, shared: dict[object, torch.Tensor] | None = None) -> QuantizedWeight:
        with torch.inference_mode(False):
            meta_fields: dict[str, torch.Tensor] = {}
            for name, source in self.storage.items():
                if shared is None:
                    meta_fields[name] = torch.empty(
                        tuple(source.shape), dtype=source.dtype, device="meta"
                    )
                else:
                    key = _build_source_cache_key(source)
                    buffer = shared.get(key)
                    if buffer is None:
                        buffer = torch.empty(
                            tuple(source.shape), dtype=source.dtype, device="meta"
                        )
                        shared[key] = buffer
                    meta_fields[name] = buffer
            return self.weight_type.from_storage(meta_fields, dict(self.metadata))

    def to_meta(self) -> QuantizedWeight:
        """Construct a zero-VRAM, zero-I/O ``meta`` :class:`QuantizedWeight` shell."""
        return self._to_meta_cached()

    def _read_cpu_fields(self) -> dict[str, torch.Tensor] | None:
        """Read only required `cpu_validated_slots` (e.g. variable-row Trellis `row_offsets`)."""
        required_fields = self.weight_type.cpu_validated_slots
        cpu_fields = {
            name: _read_limited_cpu_field(self.storage[name], name)
            for name in required_fields
            if name in self.storage
        }
        return cpu_fields or None

    def _validate_cpu_fields(
        self, cpu_fields: Mapping[str, torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """Validate required untrusted host metadata fields via an all-`meta` shell."""
        resolved = self._read_cpu_fields() if cpu_fields is None else dict(cpu_fields)
        if resolved:
            self.to_meta().validate_cpu_slots(resolved)
        return resolved or {}

    def read_cpu(self, *, max_bytes: int | None = None) -> QuantizedWeight:
        """Read all storage fields to CPU, validate CPU metadata fields, and wrap zero-copy."""
        limit = None if max_bytes is None else _require_nonnegative_int(max_bytes, "max_bytes")
        total_bytes = sum(source.nbytes for source in self.storage.values())
        if limit is not None and total_bytes > limit:
            raise ValueError(
                f"{self.weight_type.__name__} storage byte size ({total_bytes}) exceeds "
                f"max_bytes limit ({limit})."
            )
        with torch.inference_mode(False):
            cpu_fields = self._validate_cpu_fields()
            buffers: dict[str, torch.Tensor] = {}
            for name, source in self.storage.items():
                if name in cpu_fields:
                    buffers[name] = cpu_fields[name]
                elif isinstance(source, FileTensor):
                    buffers[name] = source.read_cpu(max_bytes=limit)
                else:
                    detached = source.detach()
                    buffers[name] = (
                        detached
                        if detached.device.type == "cpu" and detached.is_contiguous()
                        else detached.to("cpu").contiguous()
                    )
            return self.weight_type.from_storage(buffers, dict(self.metadata))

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
            weight_name = specs[0].weight_type.__name__
            for name, field_spec in plan.slots.items():
                if isinstance(field_spec, torch.Tensor):
                    new_storage[name] = field_spec
                elif isinstance(field_spec, ConcatSlotSpan):
                    parts: list[WeightSource] = []
                    for index, span in field_spec.parts:
                        if name not in specs[index].storage:
                            raise RuntimeError(
                                f"{weight_name} storage plan referenced unknown field {name!r} on input {index}."
                            )
                        parts.append(_apply_field_span(specs[index].storage[name], span))
                    new_storage[name] = _cat_weight_sources(parts, shape=field_spec.shape)
                else:
                    if name not in specs[0].storage:
                        raise RuntimeError(
                            f"{weight_name} storage plan referenced unknown field {name!r}."
                        )
                    new_storage[name] = _apply_field_span(specs[0].storage[name], field_spec)
            # Keep all in-memory tensor fields on a consistent device (never mix CPU + CUDA).
            if any(
                isinstance(value, torch.Tensor) and value.device.type == "cpu"
                for value in new_storage.values()
            ):
                for name, value in new_storage.items():
                    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                        new_storage[name] = value.detach().to("cpu").contiguous()
            return cls(
                weight_type=specs[0].weight_type,
                storage=new_storage,
                metadata=dict(plan.metadata),
                active_type=active_type,
            )

    def _apply_slice_plan(
        self,
        shell: QuantizedWeight,
        cpu_fields: dict[str, torch.Tensor] | None,
        normalized_dim: int,
        start: int,
        length: int,
    ) -> QuantizedWeightSpec:
        end = start + length
        if normalized_dim == 0:
            plan = shell.row_slice_plan(start, end, cpu_slots=cpu_fields)
        elif normalized_dim == 1:
            plan = shell.col_slice_plan(start, end, cpu_slots=cpu_fields)
        else:
            raise ValueError(
                f"QuantizedWeightSpec slicing only supports dim 0 or 1; got dim={normalized_dim}."
            )
        return QuantizedWeightSpec._materialize_plan((self,), plan, active_type=self.active_type)

    def narrow(self, dim: int, start: int, length: int) -> QuantizedWeightSpec:
        """Format-agnostic row (`dim=0`) or column (`dim=1`) shard via `piper-kernels` slice plans."""
        normalized_start = _require_nonnegative_int(start, "start")
        normalized_length = _require_nonnegative_int(length, "length")
        normalized_dim = _normalize_dim(dim, self.ndim)
        if normalized_dim not in (0, 1):
            raise ValueError(
                f"QuantizedWeightSpec.narrow() only supports dim 0 or 1; got dim={dim}."
            )
        shell = self.to_meta()
        cpu_fields = self._read_cpu_fields()
        return self._apply_slice_plan(
            shell, cpu_fields, normalized_dim, normalized_start, normalized_length
        )

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[QuantizedWeightSpec, ...]:
        """Format-agnostic split along `dim=0` or `dim=1`, reading any CPU metadata field once."""
        normalized_dim = _normalize_dim(dim, self.ndim)
        if normalized_dim not in (0, 1):
            raise ValueError(
                f"QuantizedWeightSpec.split() only supports dim 0 or 1; got dim={dim}."
            )
        dim_size = self.shape[normalized_dim]
        resolved = _resolve_split_sizes(sizes, dim_size)
        if sum(resolved) != dim_size:
            raise ValueError(
                f"split sizes sum ({sum(resolved)}) does not match dim {normalized_dim} size ({dim_size})."
            )
        shell = self.to_meta()
        cpu_fields = self._read_cpu_fields()
        parts: list[QuantizedWeightSpec] = []
        cursor = 0
        for size in resolved:
            parts.append(self._apply_slice_plan(shell, cpu_fields, normalized_dim, cursor, size))
            cursor += size
        return tuple(parts)

    def unbind(self, dim: int = 0) -> tuple[QuantizedWeightSpec, ...]:
        """Format-agnostic zero-payload-I/O 3-D→2-D unbind along ``dim=0`` via ``slot_slice_plans``."""
        normalized_dim = _normalize_dim(dim, self.ndim)
        if normalized_dim != 0:
            raise ValueError(f"QuantizedWeightSpec.unbind() only supports dim=0; got dim={dim}.")
        shell = self.to_meta()
        if shell.ndim != 3:
            shell.slot_slice_plans()
        cpu_fields = self._read_cpu_fields()
        plans = shell.slot_slice_plans(cpu_slots=cpu_fields)
        return tuple(
            QuantizedWeightSpec._materialize_plan((self,), plan, active_type=self.active_type)
            for plan in plans
        )

    def align_storage_layout(
        self, target: QuantizedWeightSpec | QuantizedWeight
    ) -> QuantizedWeightSpec:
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
        operation = "stack" if stack else "cat"
        _validate_nonempty_sequence(
            specs,
            QuantizedWeightSpec,
            operation=f"QuantizedWeightSpec.{operation}",
            type_label="QuantizedWeightSpec",
        )
        normalized_dim = _require_int(dim, "dim")
        active_type = specs[0].active_type
        for index, spec in enumerate(specs[1:], start=1):
            if spec.active_type is not active_type:
                raise ValueError(
                    f"QuantizedWeightSpec.{operation}() entry {index} active_type {spec.active_type!r} "
                    f"!= entry 0 active_type {active_type!r}."
                )
        shared_meta: dict[object, torch.Tensor] = {}
        shells = [spec._to_meta_cached(shared_meta) for spec in specs]
        plan_callback = QuantizedWeight.stack_plan if stack else QuantizedWeight.cat_plan
        # Fail fast on obvious cross-format/rank mismatches before reading any CPU metadata slots.
        first_ndim = int(shells[0].ndim)
        invalid_rank = (
            any(int(shell.ndim) != 2 for shell in shells) or normalized_dim not in (-3, 0)
            if stack
            else first_ndim not in (2, 3)
            or any(int(shell.ndim) != first_ndim for shell in shells[1:])
            or normalized_dim not in (-first_ndim, 0)
        )
        if any(spec.weight_type is not specs[0].weight_type for spec in specs[1:]) or invalid_rank:
            plan_callback(shells, dim=normalized_dim)
        with torch.inference_mode(False):
            cpu_fields = [spec._read_cpu_fields() for spec in specs]
            plan = plan_callback(shells, dim=normalized_dim, cpu_slots=cpu_fields)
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
    operation = "stack_checkpoint_values" if stack else "cat_checkpoint_values"
    _validate_nonempty_sequence(
        values,
        (FileTensor, QuantizedWeightSpec, torch.Tensor),
        operation=operation,
        type_label="CheckpointValue",
        entry_label="Tensor, FileTensor, or QuantizedWeightSpec",
    )
    normalized_dim = _require_int(dim, "dim")
    has_quantized = any(isinstance(value, (QuantizedWeightSpec, QuantizedWeight)) for value in values)
    if has_quantized:
        if not all(isinstance(value, (QuantizedWeightSpec, QuantizedWeight)) for value in values):
            raise TypeError(f"{operation}() cannot mix quantized and dense checkpoint values.")
        if all(isinstance(value, QuantizedWeight) for value in values):
            quantized_weights = tuple(value for value in values if isinstance(value, QuantizedWeight))
            with torch.inference_mode(False):
                return (
                    torch.stack(quantized_weights, dim=normalized_dim)
                    if stack
                    else torch.cat(quantized_weights, dim=normalized_dim)
                )
        quantized_specs = [
            value if isinstance(value, QuantizedWeightSpec) else QuantizedWeightSpec.from_weight(value)
            for value in values
            if isinstance(value, (QuantizedWeightSpec, QuantizedWeight))
        ]
        return (
            QuantizedWeightSpec.stack(quantized_specs, dim=normalized_dim)
            if stack
            else QuantizedWeightSpec.cat(quantized_specs, dim=normalized_dim)
        )

    if all(isinstance(value, FileTensor) for value in values):
        file_tensors = [value for value in values if isinstance(value, FileTensor)]
        return (
            FileTensor.stack(file_tensors, dim=normalized_dim)
            if stack
            else FileTensor.cat(file_tensors, dim=normalized_dim)
        )

    with torch.inference_mode(False):
        dense_values = [value for value in values if isinstance(value, (FileTensor, torch.Tensor))]
        has_file = any(isinstance(value, FileTensor) for value in dense_values)
        if has_file:
            meta_shells = [torch.empty(tuple(value.shape), dtype=value.dtype, device="meta") for value in dense_values]
            _ = (
                torch.stack(meta_shells, dim=normalized_dim)
                if stack
                else torch.cat(meta_shells, dim=normalized_dim)
            )
        tensors = [
            value.read_cpu() if isinstance(value, FileTensor) else value
            for value in dense_values
        ]
        if has_file:
            tensors = [tensor.detach().to("cpu").contiguous() for tensor in tensors]
        return torch.stack(tensors, dim=normalized_dim) if stack else torch.cat(tensors, dim=normalized_dim)


def cat_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic concatenation across :class:`FileTensor`, :class:`QuantizedWeightSpec`, and `Tensor`."""
    return _merge_checkpoint_values(values, dim, stack=False)


def stack_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic stacking across :class:`FileTensor`, :class:`QuantizedWeightSpec`, and `Tensor`."""
    return _merge_checkpoint_values(values, dim, stack=True)


def _build_strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in pairs:
        if key in output:
            raise ValueError(
                f"Duplicate JSON key {key!r} in {PIPER_QUANT_METADATA_KEY!r} metadata."
            )
        output[key] = value
    return output


def _reject_json_constant(token: str) -> NoReturn:
    raise ValueError(
        f"Non-standard JSON constant {token!r} in {PIPER_QUANT_METADATA_KEY!r} metadata."
    )


def decode_checkpoint_quantization(raw: str) -> dict[str, WeightMetadataSpec]:
    """Strictly decode a `piper_quantization` v3 JSON string via `piper-kernels`."""
    if not isinstance(raw, str):
        raise TypeError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata must be a str; got {type(raw).__name__}."
        )
    if (
        len(raw) > _MAX_QUANTIZATION_METADATA_BYTES
        or len(raw.encode("utf-8")) > _MAX_QUANTIZATION_METADATA_BYTES
    ):
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds "
            f"{_MAX_QUANTIZATION_METADATA_BYTES}-byte limit."
        )
    try:
        document = json.loads(
            raw,
            object_pairs_hook=_build_strict_json_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"Invalid {PIPER_QUANT_METADATA_KEY!r} JSON document: {error}") from error

    if not isinstance(document, dict):
        raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} document must be a JSON object.")
    if document.keys() != _PIPER_QUANT_ROOT_KEYS:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} document must contain only "
            f"{sorted(_PIPER_QUANT_ROOT_KEYS)}; got {sorted(document.keys())}."
        )
    version = document["format_version"]
    if type(version) is not int or version != PIPER_QUANT_FORMAT_VERSION:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} document must declare "
            f"format_version={PIPER_QUANT_FORMAT_VERSION}; got {version!r}."
        )
    weights = document["weights"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} document must declare non-empty 'weights'.")

    decoded: dict[str, WeightMetadataSpec] = {}
    for key, leaf in weights.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{PIPER_QUANT_METADATA_KEY!r} weight keys must be non-empty strings.")
        try:
            decoded[key] = decode_weight_metadata(leaf)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid quantization metadata for {key!r}: {error}") from error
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
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    # `ensure_ascii=True` guarantees UTF-8 byte length equals `len(encoded)`.
    if len(encoded) > _MAX_QUANTIZATION_METADATA_BYTES:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds "
            f"{_MAX_QUANTIZATION_METADATA_BYTES}-byte limit; "
            "export per-shard headers for very large checkpoints."
        )
    return encoded


def _merge_shard_quantization(index: SafetensorsIndex) -> dict[str, WeightMetadataSpec]:
    """Decode and consistency-check `piper_quantization` across all shards of `index`."""
    merged: dict[str, WeightMetadataSpec] = {}
    seen_raw: set[str] = set()
    for shard_path, shard_metadata in index.shard_metadata.items():
        raw = shard_metadata.get(PIPER_QUANT_METADATA_KEY)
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
    metadata_spec: WeightMetadataSpec,
    state: Mapping[str, CheckpointValue],
    consumed: set[str],
) -> QuantizedWeightSpec:
    if key in state:
        raise ValueError(
            f"Quantized weight {key!r} collides with an existing tensor key in checkpoint."
        )
    required = metadata_spec.required_slots
    missing = [slot for slot in required if f"{key}.{slot}" not in state]
    if missing:
        raise ValueError(f"Quantized weight {key!r} missing required storage slot(s): {missing}.")

    storage: dict[str, WeightSource] = {}
    for slot in (*required, *metadata_spec.optional_slots):
        flat_key = f"{key}.{slot}"
        if flat_key not in state:
            continue
        if flat_key in consumed:
            raise ValueError(
                f"Storage slot {flat_key!r} is claimed by multiple quantized weights."
            )
        value = state[flat_key]
        if isinstance(value, (QuantizedWeightSpec, QuantizedWeight)):
            raise TypeError(
                f"Storage slot {flat_key!r} for quantized weight {key!r} must be a raw tensor or FileTensor."
            )
        consumed.add(flat_key)
        storage[slot] = value

    return QuantizedWeightSpec(
        weight_type=metadata_spec.weight_type,
        storage=storage,
        metadata=metadata_spec.metadata,
    )


def fold_quantized_checkpoint(
    state: Mapping[str, CheckpointValue],
    quantized: Mapping[str, WeightMetadataSpec],
) -> dict[str, CheckpointValue]:
    """Fold `f"{key}.{slot}"` storage entries into format-agnostic :class:`QuantizedWeightSpec`s."""
    if not quantized:
        return dict(state)
    consumed: set[str] = set()
    folded_specs = {
        key: _extract_weight_storage(key, metadata_spec, state, consumed)
        for key, metadata_spec in quantized.items()
    }
    result: dict[str, CheckpointValue] = {
        key: value for key, value in state.items() if key not in consumed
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
    raw_state: dict[str, CheckpointValue] = dict(index.items())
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
            optional_slots = type(value).optional_tensor_data_names
            claimed = {
                key,
                *(f"{key}.{slot}" for slot in storage),
                *(f"{key}.{slot}" for slot in optional_slots),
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
