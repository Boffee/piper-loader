"""Handle-free `.safetensors` index and lazy tensor algebra (`FileTensor`, `SafetensorsIndex`)."""

from __future__ import annotations

import ctypes
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import torch

from . import _core
from ._packing import require_int as _require_int
from ._packing import require_nonneg_int as _require_nonneg_int

# Upper bound for metadata-only `cpu_validated_slots` reads (e.g. variable-row
# Trellis `row_offsets`), large enough for >4M int32 rows while blocking OOM DoS.
MAX_CPU_VALIDATED_SLOT_BYTES: int = 16 * 1024 * 1024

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


def _torch_dtype_from_name(name: str) -> torch.dtype:
    """Resolve a canonical Rust `DType::torch_name()` into a `torch.dtype`."""
    try:
        return _DTYPE_BY_NAME[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported torch dtype name: {name!r}") from exc


def normalize_dim(dim: int, ndim: int) -> int:
    d = _require_int(dim, "dim")
    if ndim == 0:
        raise ValueError("Cannot slice a 0-D scalar tensor.")
    if d < -ndim or d >= ndim:
        raise ValueError(
            f"Dimension out of range (expected to be in range of [-{ndim}, {ndim - 1}], got {d})."
        )
    return d + ndim if d < 0 else d


def resolve_split_sizes(sizes: int | Sequence[int], dim_size: int) -> list[int]:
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


def validate_nonempty_seq(
    items: object,
    expected_type: type | tuple[type, ...],
    *,
    op: str,
    type_label: str,
    entry_label: str | None = None,
) -> None:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence) or not items:
        raise ValueError(f"{op}() expects a non-empty sequence of {type_label}.")
    elabel = type_label if entry_label is None else entry_label
    for idx, item in enumerate(items):
        if not isinstance(item, expected_type):
            raise TypeError(f"{op}() entry {idx} must be a {elabel}; got {type(item).__name__}.")


def _bytes_to_cpu_tensor(raw: bytes, *, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """Convert raw little-endian bytes into a fresh resizable CPU tensor (1-copy)."""
    if not isinstance(raw, bytes):
        raise TypeError(f"_bytes_to_cpu_tensor expects bytes; got {type(raw).__name__}.")
    expected = math.prod(shape) * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(
            f"Raw buffer size ({len(raw)}B) does not match shape {shape} and dtype {dtype} ({expected}B)."
        )
    with torch.inference_mode(False):
        out = torch.empty(shape, dtype=dtype, device="cpu")
    if expected > 0:
        ctypes.memmove(int(out.data_ptr()), raw, expected)
    return out


class FileTensor:
    """Self-contained, handle-free lazy tensor descriptor over one or more `.safetensors` files."""

    _raw: _core.FileTensor

    def __init__(self) -> None:
        raise TypeError("Obtain FileTensor from SafetensorsIndex or open_checkpoint()")

    @classmethod
    def _create(cls, raw: _core.FileTensor) -> FileTensor:
        inst = object.__new__(cls)
        inst._raw = raw
        return inst

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FileTensor):
            return self._raw == other._raw
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._raw)

    def __repr__(self) -> str:
        return f"FileTensor(shape={self.shape}, dtype={self.dtype}, nbytes={self.nbytes})"

    def _identity_key(self) -> _core.FileTensorIdentity:
        return self._raw.identity()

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
        return _torch_dtype_from_name(self._raw.dtype)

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
        validate_nonempty_seq(tensors, FileTensor, op="FileTensor.cat", type_label="FileTensor")
        d = _require_int(dim, "dim")
        return cls._create(_core.FileTensor.cat([t._raw for t in tensors], d))

    @classmethod
    def stack(cls, tensors: Sequence[FileTensor], dim: int = 0) -> FileTensor:
        """Zero-read stacking of matching :class:`FileTensor`s along a new leading ``dim=0``."""
        validate_nonempty_seq(tensors, FileTensor, op="FileTensor.stack", type_label="FileTensor")
        first = tensors[0]
        if normalize_dim(dim, first.ndim + 1) != 0:
            raise ValueError(f"FileTensor.stack() only supports dim=0; got dim={dim}.")
        for idx, t in enumerate(tensors[1:], start=1):
            if t.shape != first.shape:
                raise ValueError(
                    f"FileTensor.stack() entry {idx} shape {t.shape} != entry 0 shape {first.shape}."
                )
            if t.dtype is not first.dtype:
                raise ValueError(
                    f"FileTensor.stack() entry {idx} dtype {t.dtype} != entry 0 dtype {first.dtype}."
                )
        return cls.cat([t.reshape((1, *t.shape)) for t in tensors], dim=0)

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
            dims = [_require_int(d, "shape dim") for d in shape[0]]
        else:
            dims = [_require_int(d, "shape dim") for d in shape]
        return FileTensor._create(self._raw.reshape(dims))

    def narrow(self, dim: int, start: int, length: int) -> FileTensor:
        """Zero-read slice along ``dim`` (supports ``dim=0``, ``dim=1``, and negative dims)."""
        d = _require_int(dim, "dim")
        s = _require_nonneg_int(start, "start")
        ln = _require_nonneg_int(length, "length")
        return FileTensor._create(self._raw.narrow(d, s, ln))

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple[FileTensor, ...]:
        """Split along ``dim`` into :class:`FileTensor` parts (section sizes or chunk size)."""
        norm_dim = normalize_dim(dim, self.ndim)
        resolved = resolve_split_sizes(sizes, self.shape[norm_dim])
        return tuple(FileTensor._create(t) for t in self._raw.split(resolved, norm_dim))

    def unbind(self, dim: int = 0) -> tuple[FileTensor, ...]:
        """Zero-read unbind along ``dim`` (removes ``dim``, matching ``torch.Tensor.unbind``)."""
        norm_dim = normalize_dim(dim, self.ndim)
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
        return _bytes_to_cpu_tensor(raw, dtype=self.dtype, shape=self.shape)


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

    def values(self) -> list[FileTensor]:
        return [self[k] for k in self]

    def items(self) -> list[tuple[str, FileTensor]]:
        return [(k, self[k]) for k in self]

    def metadata(self) -> dict[str, str]:
        return self._raw.metadata()

    def shard_metadata(self) -> dict[Path, dict[str, str]]:
        """Return per-shard ``__metadata__`` keyed by each shard's :class:`Path` in shard order."""
        return dict(self._raw.shard_metadata())

    def __getitem__(self, key: str) -> FileTensor:
        ft = self._raw.get(key)
        if ft is None:
            raise KeyError(key)
        return FileTensor._create(ft)

    def get(self, key: str) -> FileTensor | None:
        ft = self._raw.get(key)
        return None if ft is None else FileTensor._create(ft)


WeightSource = torch.Tensor | FileTensor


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
    if isinstance(src, FileTensor):
        return src.read_cpu(max_bytes=MAX_CPU_VALIDATED_SLOT_BYTES)
    if require_frozen_cpu and (src.device.type != "cpu" or src.requires_grad):
        raise ValueError(f"Host tensor {label!r} must be a frozen CPU tensor.")
    return src.detach().to("cpu").contiguous()
