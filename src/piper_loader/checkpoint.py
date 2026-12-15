"""Handle-free `.safetensors` checkpoint indexing, slicing, reshape, and quantized descriptors."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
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

from . import _core

# Upper bound for metadata-only `cpu_validated_slots` reads (e.g. variable-row
# Trellis `row_offsets`), large enough for >4M int32 rows while blocking OOM DoS.
MAX_CPU_VALIDATED_SLOT_BYTES: int = 16 * 1024 * 1024

PIPER_QUANT_METADATA_KEY: str = "piper_quantization"
PIPER_QUANT_FORMAT_VERSION: int = 3
MAX_QUANT_METADATA_BYTES: int = 16 * 1024 * 1024
_PIPER_QUANT_ROOT_KEYS: frozenset[str] = frozenset({"format_version", "weights"})

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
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


def torch_dtype_from_name(name: str) -> torch.dtype:
    """Resolve a canonical Rust `DType::torch_name()` into a `torch.dtype`."""
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported torch dtype name: {name!r}") from exc


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


def _require_nonneg_int(value: object, name: str) -> int:
    iv = _require_int(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0; got {iv}.")
    return iv


def _normalize_dim(dim: int, ndim: int) -> int:
    d = _require_int(dim, "dim")
    if ndim == 0:
        raise ValueError("Cannot slice a 0-D scalar tensor.")
    if d < -ndim or d >= ndim:
        raise ValueError(
            f"Dimension out of range (expected to be in range of [-{ndim}, {ndim - 1}], got {d})."
        )
    return d + ndim if d < 0 else d


def _resolve_split_sizes(sizes: int | Sequence[int], dim_size: int) -> list[int]:
    if isinstance(sizes, int) and not isinstance(sizes, bool):
        if sizes <= 0:
            raise ValueError(f"split size must be > 0; got {sizes}.")
        if dim_size == 0:
            return [0]
        full, rem = divmod(dim_size, sizes)
        return [sizes] * full + ([rem] if rem else [])
    if isinstance(sizes, Sequence) and not isinstance(sizes, (str, bytes)):
        return [_require_nonneg_int(s, "split size") for s in sizes]
    raise TypeError(f"split sizes must be an int or sequence of ints; got {type(sizes).__name__}.")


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
    """Apply a `piper_kernels.weights` slice plan span to a `FileSlice` or CPU `Tensor`."""
    if span is None:
        return src
    if not isinstance(span, (SlotSpan, StridedSlotSpan, GatherSlotSpan)):
        raise TypeError(f"Unsupported slice span type: {type(span).__name__}.")
    if not isinstance(src, FileSlice):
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
    return FileSlice._create(raw)


def _concat_weight_sources(parts: Sequence[WeightSource], *, shape: tuple[int, ...]) -> WeightSource:
    """Concatenate slot sources along `dim=0` (zero-I/O when all parts are `FileSlice`s)."""
    if all(isinstance(p, FileSlice) for p in parts):
        file_parts = [p for p in parts if isinstance(p, FileSlice)]
        return FileSlice.cat(file_parts, dim=0).reshape(shape)
    cpu_parts = [
        p.read_cpu() if isinstance(p, FileSlice) else p.detach().to("cpu").contiguous()
        for p in parts
    ]
    return (
        cpu_parts[0].clone(memory_format=torch.contiguous_format)
        if len(cpu_parts) == 1
        else torch.cat(cpu_parts, dim=0)
    ).reshape(shape)


def _source_cache_key(src: WeightSource) -> object:
    if isinstance(src, FileSlice):
        return ("file", src._identity_key(), src.shape, src.dtype)
    if src.device.type != "meta" and src.numel() > 0:
        return ("tensor", src.device, int(src.data_ptr()), tuple(src.shape), src.dtype)
    return ("tensor", id(src))


def bytes_to_cpu_tensor(raw: bytes, *, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """Convert raw little-endian bytes into a fresh resizable CPU tensor."""
    if not raw:
        return torch.empty(shape, dtype=dtype)
    buf = bytearray(raw)
    return torch.frombuffer(buf, dtype=torch.uint8).clone().view(dtype).reshape(shape)


def read_bounded_cpu_slot(
    src: WeightSource,
    label: str,
    *,
    require_frozen_cpu: bool = False,
) -> torch.Tensor:
    """Read a host metadata slot enforcing `MAX_CPU_VALIDATED_SLOT_BYTES`."""
    if src.nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
        raise ValueError(
            f"Quantized metadata slot {label!r} byte size ({src.nbytes}) exceeds "
            f"max_bytes limit ({MAX_CPU_VALIDATED_SLOT_BYTES})."
        )
    if isinstance(src, FileSlice):
        return src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
    if require_frozen_cpu and (src.device.type != "cpu" or src.requires_grad):
        raise ValueError(f"Host tensor {label!r} must be a frozen CPU tensor.")
    return src.detach().to("cpu").contiguous()


@dataclass(frozen=True, slots=True, init=False)
class FileSlice:
    """Self-contained, handle-free byte-layout slice into one or more `.safetensors` files."""

    _raw: _core.TensorSlice

    def __init__(self) -> None:
        raise TypeError("Obtain FileSlice from SafetensorsIndex or open_checkpoint()")

    @classmethod
    def _create(cls, raw: _core.TensorSlice) -> FileSlice:
        inst = object.__new__(cls)
        object.__setattr__(inst, "_raw", raw)
        return inst

    def _identity_key(self) -> _core.SliceIdentity:
        return self._raw.identity()

    @property
    def files(self) -> tuple[Path, ...]:
        """Unique backing checkpoint file paths referenced by this slice in segment order."""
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
        return torch_dtype_from_name(self._raw.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._raw.shape)

    @property
    def ndim(self) -> int:
        return self._raw.ndim

    def numel(self) -> int:
        return self._raw.numel()

    @classmethod
    def cat(cls, slices: Sequence[FileSlice], dim: int = 0) -> FileSlice:
        """Zero-read concatenation of :class:`FileSlice`s along ``dim=0`` (across shards/files)."""
        if isinstance(slices, (str, bytes)) or not isinstance(slices, Sequence) or not slices:
            raise ValueError("FileSlice.cat() expects a non-empty sequence of FileSlice.")
        for idx, sl in enumerate(slices):
            if not isinstance(sl, FileSlice):
                raise TypeError(
                    f"FileSlice.cat() entry {idx} must be a FileSlice; got {type(sl).__name__}."
                )
        d = _require_int(dim, "dim")
        return cls._create(_core.TensorSlice.cat([sl._raw for sl in slices], d))

    @classmethod
    def stack(cls, slices: Sequence[FileSlice], dim: int = 0) -> FileSlice:
        """Zero-read stacking of matching :class:`FileSlice`s along a new leading ``dim=0``."""
        if isinstance(slices, (str, bytes)) or not isinstance(slices, Sequence) or not slices:
            raise ValueError("FileSlice.stack() expects a non-empty sequence of FileSlice.")
        for idx, sl in enumerate(slices):
            if not isinstance(sl, FileSlice):
                raise TypeError(
                    f"FileSlice.stack() entry {idx} must be a FileSlice; got {type(sl).__name__}."
                )
        first = slices[0]
        if _normalize_dim(dim, first.ndim + 1) != 0:
            raise ValueError(f"FileSlice.stack() only supports dim=0; got dim={dim}.")
        for idx, sl in enumerate(slices[1:], start=1):
            if sl.shape != first.shape:
                raise ValueError(
                    f"FileSlice.stack() entry {idx} shape {sl.shape} != entry 0 shape {first.shape}."
                )
            if sl.dtype is not first.dtype:
                raise ValueError(
                    f"FileSlice.stack() entry {idx} dtype {sl.dtype} != entry 0 dtype {first.dtype}."
                )
        return cls.cat([sl.reshape((1, *sl.shape)) for sl in slices], dim=0)

    def reshape(self, *shape: int | Sequence[int]) -> FileSlice:
        """Metadata-only reshape preserving exact physical bytes (zero disk I/O).

        Accepts either ``slice.reshape(a, b)`` or ``slice.reshape((a, b))``,
        supporting at most one ``-1`` inferred dimension.
        """
        if not shape:
            raise TypeError("reshape() missing 1 required positional argument: 'shape'")
        if (
            len(shape) == 1
            and isinstance(shape[0], Sequence)
            and not isinstance(shape[0], (str, bytes))
        ):
            dims = [_require_int(d, "shape dim") for d in shape[0]]
        else:
            dims = [_require_int(d, "shape dim") for d in shape]
        return FileSlice._create(self._raw.reshape(dims))

    def narrow(self, dim: int, start: int, length: int) -> FileSlice:
        """Zero-read slice along ``dim`` (supports ``dim=0``, ``dim=1``, and negative dims)."""
        d = _require_int(dim, "dim")
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        return FileSlice._create(self._raw.narrow(d, s, ln))

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[FileSlice, ...]:
        """Split along ``dim`` into :class:`FileSlice` parts (section sizes or chunk size)."""
        norm_dim = _normalize_dim(dim, self.ndim)
        resolved = _resolve_split_sizes(sizes, self.shape[norm_dim])
        return tuple(FileSlice._create(s) for s in self._raw.split(resolved, norm_dim))

    def unbind(self, dim: int = 0) -> tuple[FileSlice, ...]:
        """Zero-read unbind along ``dim`` (removes ``dim``, matching ``torch.Tensor.unbind``)."""
        norm_dim = _normalize_dim(dim, self.ndim)
        out_shape = (*self.shape[:norm_dim], *self.shape[norm_dim + 1 :])
        return tuple(
            self.narrow(norm_dim, idx, 1).reshape(out_shape) for idx in range(self.shape[norm_dim])
        )

    def read_bytes(self, *, max_bytes: int | None = None) -> bytes:
        """Read exact raw bytes from disk, optionally enforcing a ``max_bytes`` ceiling."""
        limit = (
            None
            if max_bytes is None
            else min(_require_nonneg_int(max_bytes, "max_bytes"), (1 << 64) - 1)
        )
        return self._raw.read_bytes(limit)

    def read_cpu(self, *, max_bytes: int | None = None) -> torch.Tensor:
        """Read exact bytes from disk into a fresh resizable CPU tensor."""
        raw = self.read_bytes(max_bytes=max_bytes)
        return bytes_to_cpu_tensor(raw, dtype=self.dtype, shape=self.shape)


class SafetensorsIndex:
    """Handle-free index over a `.safetensors` file or sharded `*.safetensors.index.json`."""

    _raw: _core.SafetensorsIndex

    def __init__(self) -> None:
        raise TypeError("Construct SafetensorsIndex via SafetensorsIndex.open()")

    @classmethod
    def _from_raw(cls, raw: _core.SafetensorsIndex) -> SafetensorsIndex:
        inst = object.__new__(cls)
        inst._raw = raw
        return inst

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

    def values(self) -> list[FileSlice]:
        return [self[k] for k in self]

    def items(self) -> list[tuple[str, FileSlice]]:
        return [(k, self[k]) for k in self]

    def metadata(self) -> dict[str, str]:
        return self._raw.metadata()

    def shard_metadata(self) -> dict[Path, dict[str, str]]:
        """Return per-shard ``__metadata__`` keyed by each shard's :class:`Path` in shard order."""
        return dict(self._raw.shard_metadata())

    def __getitem__(self, key: str) -> FileSlice:
        sl = self._raw.get(key)
        if sl is None:
            raise KeyError(key)
        return FileSlice._create(sl)

    def get(self, key: str) -> FileSlice | None:
        sl = self._raw.get(key)
        return None if sl is None else FileSlice._create(sl)


WeightSource = torch.Tensor | FileSlice


@dataclass(frozen=True, slots=True)
class QuantizedSpec:
    """Handle-free quantized weight descriptor bridging to `piper_kernels.weights.QuantizedWeight`."""

    wrapper_type: type[QuantizedWeight]
    storage: Mapping[str, WeightSource]
    metadata: Mapping[str, object]
    active_type: type[torch.Tensor] | None = None
    _logical_meta: tuple[tuple[int, ...], torch.dtype] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def _resolve_logical_meta(self) -> tuple[tuple[int, ...], torch.dtype]:
        cached = self._logical_meta
        if cached is None:
            shell = self.to_meta()
            cached = (tuple(int(d) for d in shell.shape), shell.dtype)
            object.__setattr__(self, "_logical_meta", cached)
        return cached

    @classmethod
    def from_weight(
        cls,
        weight: QuantizedWeight,
        *,
        active_type: type[torch.Tensor] | None = None,
    ) -> QuantizedSpec:
        """Build a :class:`QuantizedSpec` zero-copy around an in-memory :class:`QuantizedWeight`."""
        if not isinstance(weight, QuantizedWeight):
            raise TypeError(f"weight must be a QuantizedWeight; got {type(weight).__name__}.")
        storage, metadata = weight.as_storage()
        return cls(
            wrapper_type=type(weight),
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
        return self.wrapper_type if self.active_type is None else self.active_type

    @property
    def needs_transcode(self) -> bool:
        return self.resolved_active_type is not self.wrapper_type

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
            return self.wrapper_type.from_storage(meta_slots, dict(self.metadata))

    def to_meta(self) -> QuantizedWeight:
        """Construct a zero-VRAM, zero-I/O ``meta`` :class:`QuantizedWeight` shell."""
        return self._to_meta_cached()

    def _read_cpu_slots(self) -> dict[str, torch.Tensor] | None:
        """Read only required `cpu_validated_slots` (e.g. variable-row Trellis `row_offsets`)."""
        req_slots = self.wrapper_type.cpu_validated_slots
        cpu_slots = {
            name: read_bounded_cpu_slot(self.storage[name], name)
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
                f"{self.wrapper_type.__name__} storage byte size ({total_bytes}) exceeds "
                f"max_bytes limit ({limit})."
            )
        with torch.inference_mode(False):
            cpu_slots = self._validate_cpu_slots()
            bufs: dict[str, torch.Tensor] = {}
            for name, src in self.storage.items():
                if name in cpu_slots:
                    bufs[name] = cpu_slots[name]
                elif isinstance(src, FileSlice):
                    bufs[name] = src.read_cpu(max_bytes=limit)
                else:
                    detached = src.detach()
                    bufs[name] = (
                        detached
                        if detached.device.type == "cpu" and detached.is_contiguous()
                        else detached.to("cpu").contiguous()
                    )
            return self.wrapper_type.from_storage(bufs, dict(self.metadata))

    @classmethod
    def _materialize_plan(
        cls,
        specs: Sequence[QuantizedSpec],
        plan: StoragePlan,
        *,
        active_type: type[torch.Tensor] | None,
    ) -> QuantizedSpec:
        with torch.inference_mode(False):
            new_storage: dict[str, WeightSource] = {}
            wname = specs[0].wrapper_type.__name__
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
                wrapper_type=specs[0].wrapper_type,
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
    ) -> QuantizedSpec:
        end = start + length
        if norm_dim == 0:
            plan = shell.row_slice_plan(start, end, cpu_slots=cpu_slots)
        elif norm_dim == 1:
            plan = shell.col_slice_plan(start, end, cpu_slots=cpu_slots)
        else:
            raise ValueError(f"QuantizedSpec slicing only supports dim 0 or 1; got dim={norm_dim}.")
        return QuantizedSpec._materialize_plan((self,), plan, active_type=self.active_type)

    def narrow(self, dim: int, start: int, length: int) -> QuantizedSpec:
        """Format-agnostic row (`dim=0`) or column (`dim=1`) shard via `piper-kernels` slice plans."""
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim not in (0, 1):
            raise ValueError(f"QuantizedSpec.narrow() only supports dim 0 or 1; got dim={dim}.")
        cpu_slots = self._read_cpu_slots()
        return self._apply_slice_plan(shell, cpu_slots, norm_dim, s, ln)

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[QuantizedSpec, ...]:
        """Format-agnostic split along `dim=0` or `dim=1`, reading any CPU metadata slot once."""
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim not in (0, 1):
            raise ValueError(f"QuantizedSpec.split() only supports dim 0 or 1; got dim={dim}.")
        dim_size = int(shell.shape[norm_dim])
        resolved = _resolve_split_sizes(sizes, dim_size)
        if sum(resolved) != dim_size:
            raise ValueError(
                f"split sizes sum ({sum(resolved)}) does not match dim {norm_dim} size ({dim_size})."
            )
        cpu_slots = self._read_cpu_slots()
        parts: list[QuantizedSpec] = []
        cursor = 0
        for sz in resolved:
            parts.append(self._apply_slice_plan(shell, cpu_slots, norm_dim, cursor, sz))
            cursor += sz
        return tuple(parts)

    def unbind(self, dim: int = 0) -> tuple[QuantizedSpec, ...]:
        """Format-agnostic zero-payload-I/O 3-D→2-D unbind along ``dim=0`` via ``slot_slice_plans``."""
        shell = self.to_meta()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim != 0:
            raise ValueError(f"QuantizedSpec.unbind() only supports dim=0; got dim={dim}.")
        if shell.ndim != 3:
            shell.slot_slice_plans()
        cpu_slots = self._read_cpu_slots()
        plans = shell.slot_slice_plans(cpu_slots=cpu_slots)
        return tuple(
            QuantizedSpec._materialize_plan((self,), plan, active_type=self.active_type)
            for plan in plans
        )

    def align_storage_layout(self, target: QuantizedSpec | QuantizedWeight) -> QuantizedSpec:
        """Align storage layout to ``target`` with zero payload I/O (returns ``self`` if matching)."""
        if isinstance(target, QuantizedSpec):
            target_meta = target.to_meta()
        elif isinstance(target, QuantizedWeight):
            target_meta = target
        else:
            raise TypeError(
                f"target must be a QuantizedSpec or QuantizedWeight; got {type(target).__name__}."
            )
        with torch.inference_mode(False):
            plan = self.to_meta().align_storage_layout_plan(target_meta)
            if plan is None:
                return self
            return QuantizedSpec._materialize_plan(
                (self,), plan, active_type=self.active_type
            )

    @classmethod
    def _merge_specs(
        cls,
        specs: Sequence[QuantizedSpec],
        dim: int,
        *,
        stack: bool,
    ) -> QuantizedSpec:
        op = "stack" if stack else "cat"
        if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence) or not specs:
            raise ValueError(f"QuantizedSpec.{op}() expects a non-empty sequence of QuantizedSpec.")
        for idx, sp in enumerate(specs):
            if not isinstance(sp, QuantizedSpec):
                raise TypeError(
                    f"QuantizedSpec.{op}() entry {idx} must be a QuantizedSpec; got {type(sp).__name__}."
                )
        d = _require_int(dim, "dim")
        active_type = specs[0].active_type
        for idx, sp in enumerate(specs[1:], start=1):
            if sp.active_type is not active_type:
                raise ValueError(
                    f"QuantizedSpec.{op}() entry {idx} active_type {sp.active_type!r} "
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
        if any(sp.wrapper_type is not specs[0].wrapper_type for sp in specs[1:]) or invalid_rank:
            plan_fn(shells, dim=d)
        with torch.inference_mode(False):
            cpu_slots = [sp._read_cpu_slots() for sp in specs]
            plan = plan_fn(shells, dim=d, cpu_slots=cpu_slots)
            return cls._materialize_plan(specs, plan, active_type=active_type)

    @classmethod
    def cat(cls, specs: Sequence[QuantizedSpec], dim: int = 0) -> QuantizedSpec:
        """Format-agnostic concatenation of 2-D or 3-D :class:`QuantizedSpec`s along ``dim=0``.

        Zero-payload-I/O when all inputs are file-backed; mixed file/tensor inputs materialize
        their concatenated slot on CPU.
        """
        return cls._merge_specs(specs, dim, stack=False)

    @classmethod
    def stack(cls, specs: Sequence[QuantizedSpec], dim: int = 0) -> QuantizedSpec:
        """Format-agnostic stacking of 2-D :class:`QuantizedSpec`s into 3-D along ``dim=0``.

        Zero-payload-I/O when all inputs are file-backed; covers both multi-expert stacking and
        1-slot 2-D→3-D promotion (`QuantizedSpec.stack([spec])`).
        """
        return cls._merge_specs(specs, dim, stack=True)


CheckpointValue = WeightSource | QuantizedSpec


def _merge_checkpoint_values(
    values: Sequence[CheckpointValue],
    dim: int,
    *,
    stack: bool,
) -> CheckpointValue:
    op = "stack_checkpoint_values" if stack else "cat_checkpoint_values"
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError(f"{op}() expects a non-empty sequence of CheckpointValue.")
    d = _require_int(dim, "dim")
    for idx, v in enumerate(values):
        if not isinstance(v, (FileSlice, QuantizedSpec, torch.Tensor)):
            raise TypeError(
                f"{op}() entry {idx} must be a Tensor, FileSlice, or QuantizedSpec; "
                f"got {type(v).__name__}."
            )
    has_quant = any(isinstance(v, (QuantizedSpec, QuantizedWeight)) for v in values)
    if has_quant:
        if not all(isinstance(v, (QuantizedSpec, QuantizedWeight)) for v in values):
            raise TypeError(f"{op}() cannot mix quantized and dense checkpoint values.")
        if all(isinstance(v, QuantizedWeight) for v in values):
            q_weights = tuple(v for v in values if isinstance(v, QuantizedWeight))
            with torch.inference_mode(False):
                return torch.stack(q_weights, dim=d) if stack else torch.cat(q_weights, dim=d)
        q_specs = [
            v if isinstance(v, QuantizedSpec) else QuantizedSpec.from_weight(v)
            for v in values
            if isinstance(v, (QuantizedSpec, QuantizedWeight))
        ]
        return QuantizedSpec.stack(q_specs, dim=d) if stack else QuantizedSpec.cat(q_specs, dim=d)

    if all(isinstance(v, FileSlice) for v in values):
        f_slices = [v for v in values if isinstance(v, FileSlice)]
        return FileSlice.stack(f_slices, dim=d) if stack else FileSlice.cat(f_slices, dim=d)

    with torch.inference_mode(False):
        tensors = [
            v.read_cpu() if isinstance(v, FileSlice) else v
            for v in values
            if isinstance(v, (FileSlice, torch.Tensor))
        ]
        if any(isinstance(v, FileSlice) for v in values):
            tensors = [t.detach().to("cpu").contiguous() for t in tensors]
        return torch.stack(tensors, dim=d) if stack else torch.cat(tensors, dim=d)


def cat_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic concatenation across :class:`FileSlice`, :class:`QuantizedSpec`, and `Tensor`."""
    return _merge_checkpoint_values(values, dim, stack=False)


def stack_checkpoint_values(values: Sequence[CheckpointValue], dim: int = 0) -> CheckpointValue:
    """Format-agnostic stacking across :class:`FileSlice`, :class:`QuantizedSpec`, and `Tensor`."""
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
    if len(raw) > MAX_QUANT_METADATA_BYTES or len(raw.encode("utf-8")) > MAX_QUANT_METADATA_BYTES:
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds {MAX_QUANT_METADATA_BYTES}-byte limit."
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
        len(encoded) > MAX_QUANT_METADATA_BYTES
        or len(encoded.encode("utf-8")) > MAX_QUANT_METADATA_BYTES
    ):
        raise ValueError(
            f"{PIPER_QUANT_METADATA_KEY!r} metadata exceeds {MAX_QUANT_METADATA_BYTES}-byte limit; "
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
) -> QuantizedSpec:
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
        if isinstance(val, (QuantizedSpec, QuantizedWeight)):
            raise TypeError(
                f"Storage slot {flat_key!r} for quantized weight {key!r} must be a raw tensor or FileSlice."
            )
        consumed.add(flat_key)
        storage[slot] = val

    qspec = QuantizedSpec(
        wrapper_type=meta_spec.weight_type,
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
    """Fold `f"{key}.{slot}"` storage entries into format-agnostic :class:`QuantizedSpec`s."""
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
    :class:`FileSlice` handles and quantized weights declared in
    ``__metadata__["piper_quantization"]`` (``format_version=3``) are validated
    across all shards and folded into :class:`QuantizedSpec` descriptors.
    """
    index = (
        source
        if isinstance(source, SafetensorsIndex)
        else SafetensorsIndex.open(source, allow_external_symlinks=allow_external_symlinks)
    )
    raw_state: dict[str, CheckpointValue] = {key: index[key] for key in index}
    quantized = _merge_shard_quantization(index)
    return fold_quantized_checkpoint(raw_state, quantized)


def prepare_quantized_export(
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
