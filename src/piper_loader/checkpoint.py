"""Handle-free `.safetensors` checkpoint indexing, row slicing, and quantized descriptors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import _core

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


@dataclass(frozen=True, slots=True)
class FileSlice:
    """Zero-copy byte-range slice into an opened :class:`SafetensorsIndex`."""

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

    def narrow(self, dim: int, start: int, length: int) -> FileSlice:
        """Zero-copy contiguous dim-0 row slice (for TP / EP sharding)."""
        if dim != 0:
            raise ValueError(f"FileSlice.narrow() only supports dim=0; got dim={dim}.")
        return FileSlice(index=self.index, _raw=self._raw.narrow_dim0(start, length))

    def split(self, sizes: Sequence[int], dim: int = 0) -> tuple[FileSlice, ...]:
        """Split dim 0 into contiguous :class:`FileSlice` parts."""
        if dim != 0:
            raise ValueError(f"FileSlice.split() only supports dim=0; got dim={dim}.")
        return tuple(FileSlice(index=self.index, _raw=s) for s in self._raw.split_dim0(list(sizes)))

    def read_cpu(self) -> torch.Tensor:
        """Read exact bytes from disk into a fresh resizable CPU tensor."""
        raw = self.index._raw.read_bytes(self._raw)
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

    def metadata(self) -> dict[str, str]:
        return self._raw.metadata()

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

    @property
    def resolved_active_type(self) -> type[Any]:
        if self.active_type is not None:
            return self.active_type
        default_active = getattr(self.wrapper_type, "default_active_type", None)
        return default_active if isinstance(default_active, type) else self.wrapper_type

    @property
    def needs_transcode(self) -> bool:
        return self.resolved_active_type is not self.wrapper_type
