"""Handle-free `.safetensors` checkpoint indexing, slicing, reshape, and quantized descriptors."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from piper_kernels.weights import (
    ColSlicePlan,
    GatherSlotSpan,
    RowSlicePlan,
    SlotSpan,
    StridedSlotSpan,
)

from . import _core

# Upper bound for metadata-only `cpu_validated_slots` reads (e.g. variable-row
# Trellis `row_offsets`), large enough for >4M int32 rows while blocking OOM DoS.
MAX_CPU_VALIDATED_SLOT_BYTES: int = 16 * 1024 * 1024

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


class _SliceableQuantized(Protocol):
    @property
    def ndim(self) -> int: ...
    @property
    def shape(self) -> torch.Size: ...
    @property
    def dtype(self) -> torch.dtype: ...
    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> RowSlicePlan: ...
    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> ColSlicePlan: ...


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


def _apply_slot_span(src: WeightSource, span: object) -> WeightSource:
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
    return FileSlice(index=src.index, _raw=raw)


@dataclass(frozen=True, slots=True)
class FileSlice:
    """Handle-free byte-layout slice into an opened :class:`SafetensorsIndex`."""

    index: SafetensorsIndex
    _raw: _core.TensorSlice

    @property
    def file_id(self) -> int:
        return self._raw.file_id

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
        return FileSlice(index=self.index, _raw=self._raw.reshape(dims))

    def narrow(self, dim: int, start: int, length: int) -> FileSlice:
        """Zero-read slice along ``dim`` (supports ``dim=0``, ``dim=1``, and negative dims)."""
        d = _require_int(dim, "dim")
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        return FileSlice(index=self.index, _raw=self._raw.narrow(d, s, ln))

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[FileSlice, ...]:
        """Split along ``dim`` into :class:`FileSlice` parts (section sizes or chunk size)."""
        norm_dim = _normalize_dim(dim, self.ndim)
        resolved = _resolve_split_sizes(sizes, self.shape[norm_dim])
        return tuple(
            FileSlice(index=self.index, _raw=s) for s in self._raw.split(resolved, norm_dim)
        )

    def read_bytes(self, *, max_bytes: int | None = None) -> bytes:
        """Read exact raw bytes from disk, optionally enforcing a ``max_bytes`` ceiling."""
        limit = (
            None
            if max_bytes is None
            else min(_require_nonneg_int(max_bytes, "max_bytes"), (1 << 64) - 1)
        )
        return self.index._raw.read_bytes(self._raw, limit)

    def read_cpu(self, *, max_bytes: int | None = None) -> torch.Tensor:
        """Read exact bytes from disk into a fresh resizable CPU tensor."""
        raw = self.read_bytes(max_bytes=max_bytes)
        if not raw:
            return torch.empty(self.shape, dtype=self.dtype)
        buf = bytearray(raw)
        t = torch.frombuffer(buf, dtype=torch.uint8).clone()
        return t.view(self.dtype).reshape(self.shape)


class SafetensorsIndex:
    """Handle-free index over a `.safetensors` file or sharded `*.safetensors.index.json`."""

    def __init__(self, raw: _core.SafetensorsIndex) -> None:
        self._raw = raw

    @classmethod
    def open(cls, path: str | Path, *, allow_external_symlinks: bool = True) -> SafetensorsIndex:
        return cls(_core.SafetensorsIndex.open(str(path), allow_external_symlinks))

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
        return FileSlice(index=self, _raw=sl)

    def get(self, key: str) -> FileSlice | None:
        sl = self._raw.get(key)
        return None if sl is None else FileSlice(index=self, _raw=sl)


WeightSource = torch.Tensor | FileSlice


@dataclass(frozen=True, slots=True)
class QuantizedSpec:
    """Handle-free quantized weight descriptor bridging to `piper_kernels.weights.QuantizedWeight`."""

    wrapper_type: type[Any]
    storage: Mapping[str, WeightSource]
    metadata: Mapping[str, Any]
    active_type: type[Any] | None = None
    _logical_meta: tuple[tuple[int, ...], torch.dtype] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def _resolve_logical_meta(self) -> tuple[tuple[int, ...], torch.dtype]:
        cached = self._logical_meta
        if cached is None:
            shell = self._build_meta_shell()
            cached = (tuple(int(d) for d in shell.shape), shell.dtype)
            object.__setattr__(self, "_logical_meta", cached)
        return cached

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
    def resolved_active_type(self) -> type[Any]:
        if self.active_type is not None:
            return self.active_type
        default_active = getattr(self.wrapper_type, "default_active_type", None)
        return default_active if isinstance(default_active, type) else self.wrapper_type

    @property
    def needs_transcode(self) -> bool:
        return self.resolved_active_type is not self.wrapper_type

    def _build_meta_shell(self) -> _SliceableQuantized:
        """Construct a zero-VRAM, zero-I/O `meta` wrapper shell."""
        with torch.inference_mode(False):
            meta_slots = {
                name: torch.empty(
                    src.shape if isinstance(src, FileSlice) else tuple(src.shape),
                    dtype=src.dtype,
                    device="meta",
                )
                for name, src in self.storage.items()
            }
            shell: _SliceableQuantized = self.wrapper_type.from_storage(
                meta_slots, dict(self.metadata)
            )
        return shell

    def _read_cpu_slots(self) -> dict[str, torch.Tensor] | None:
        """Read only required `cpu_validated_slots` (e.g. variable-row Trellis `row_offsets`)."""
        req_slots: tuple[str, ...] = getattr(self.wrapper_type, "cpu_validated_slots", ())
        cpu_slots: dict[str, torch.Tensor] = {}
        for name in req_slots:
            if name in self.storage:
                src = self.storage[name]
                cpu_slots[name] = (
                    src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
                    if isinstance(src, FileSlice)
                    else src.detach().to("cpu")
                )
        return cpu_slots or None

    def _apply_slice_plan(
        self,
        shell: _SliceableQuantized,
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
        new_storage: dict[str, WeightSource] = {}
        for name, span in plan.slots.items():
            if name not in self.storage:
                raise RuntimeError(
                    f"{self.wrapper_type.__name__} slice plan referenced unknown slot {name!r}."
                )
            new_storage[name] = _apply_slot_span(self.storage[name], span)
        return QuantizedSpec(
            wrapper_type=self.wrapper_type,
            storage=new_storage,
            metadata=dict(plan.metadata),
            active_type=self.active_type,
        )

    def narrow(self, dim: int, start: int, length: int) -> QuantizedSpec:
        """Format-agnostic row (`dim=0`) or column (`dim=1`) shard via `piper-kernels` slice plans."""
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        shell = self._build_meta_shell()
        norm_dim = _normalize_dim(dim, int(shell.ndim))
        if norm_dim not in (0, 1):
            raise ValueError(f"QuantizedSpec.narrow() only supports dim 0 or 1; got dim={dim}.")
        cpu_slots = self._read_cpu_slots()
        return self._apply_slice_plan(shell, cpu_slots, norm_dim, s, ln)

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[QuantizedSpec, ...]:
        """Format-agnostic split along `dim=0` or `dim=1`, reading any CPU metadata slot once."""
        shell = self._build_meta_shell()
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
