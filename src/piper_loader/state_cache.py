"""General read/write fixed-size runtime state cache backed by VRAM and pinned host RAM."""

from __future__ import annotations

import contextlib
import math
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Self

import torch
from piper_kernels.cache import (
    SlotCache,
    TieredSlab,
    cache_fetch_,
    cache_put_,
    slot_cache_storage_specs,
)

from ._packing import (
    PackedField,
    align_up,
    allocated_device_bytes,
    make_strided_view,
    require_bool,
    require_nonneg_int,
    require_pos_int,
    sync_if_live_cuda,
    validate_id_tensor,
)
from .weight_store import resolve_device


@dataclass(frozen=True, slots=True)
class _PackedLayout:
    """Contiguous 64B-aligned byte layout for fixed-size multi-field entries."""

    fields: tuple[PackedField, ...]
    field_names: frozenset[str]
    entry_bytes: int

    @classmethod
    def from_entry_specs(
        cls, specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]]
    ) -> tuple[int, Self]:
        if not specs:
            raise ValueError("specs must contain at least one field.")
        max_entries: int | None = None
        fields: list[PackedField] = []
        offset = 0
        for name, (raw_shape, dtype) in specs.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Field {name!r} dtype must be a torch.dtype; got {dtype!r}.")
            if not raw_shape:
                raise ValueError(
                    f"Spec field {name!r} must have leading max_entries dim; got shape=()."
                )
            lead = require_pos_int(raw_shape[0], f"Spec field {name!r} leading dim")
            if max_entries is None:
                max_entries = lead
            elif lead != max_entries:
                raise ValueError(
                    f"Spec field {name!r} leading dim ({lead}) != expected max_entries ({max_entries})."
                )
            shape = tuple(require_pos_int(d, f"Field {name!r} dim") for d in raw_shape[1:])
            nbytes = math.prod(shape) * dtype.itemsize
            fields.append(PackedField(name, dtype, shape, nbytes, offset))
            offset = align_up(offset + nbytes)
        assert max_entries is not None
        return max_entries, cls(tuple(fields), frozenset(f.name for f in fields), offset)

    def make_views(self, buf_u8: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({f.name: make_strided_view(buf_u8, f) for f in self.fields})


def _slot_cache_dir_bytes(num_items: int, num_resident: int, num_scratch: int) -> int:
    specs = slot_cache_storage_specs(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch, policy="s3_fifo"
    )
    return sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())


def _is_live_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type != "meta" and type(tensor) is torch.Tensor


def _copy_if_live(dst: torch.Tensor, source: torch.Tensor | None) -> None:
    if source is not None and _is_live_tensor(dst) and _is_live_tensor(source):
        dst.copy_(source, non_blocking=False)


def _copy_to_pageable_cpu(source: torch.Tensor) -> torch.Tensor | None:
    if not _is_live_tensor(source):
        return None
    with torch.inference_mode(False):
        saved = torch.empty(source.shape, dtype=torch.uint8, device="cpu")
        saved.copy_(source, non_blocking=False)
        return saved


def _alloc_host_buffer(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if device.type == "meta":
        return torch.empty(shape, dtype=torch.uint8, device="meta")
    return torch.empty(shape, dtype=torch.uint8, pin_memory=True)


def _budget_bounds(max_entries: int, num_scratch: int, entry_bytes: int) -> tuple[int, int]:
    full = (max_entries + 1) * entry_bytes + max_entries * 4
    min_offload = num_scratch * entry_bytes + _slot_cache_dir_bytes(max_entries, 0, num_scratch)
    return min(min_offload, full), full


def _plan_resident_slots(
    *, max_entries: int, num_scratch: int, entry_bytes: int, vram_bytes: int
) -> int:
    lo, hi, best_r = 0, max_entries - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        needed = (mid + num_scratch) * entry_bytes + _slot_cache_dir_bytes(
            max_entries, mid, num_scratch
        )
        if needed <= vram_bytes:
            best_r, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best_r


@dataclass(frozen=True, slots=True)
class StateBuffer:
    """Zero-copy packed GPU staging buffer and per-field views for `StateCache.put()`."""

    buffer: torch.Tensor
    views: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class _LoadedState:
    dev_backing: torch.Tensor | None
    dev_buf: torch.Tensor
    host_buf: torch.Tensor | None
    slot_cache: SlotCache | None
    views: Mapping[str, torch.Tensor]
    slot_map: torch.Tensor
    vram_bytes: int


class StateCache:
    """Read/write fixed-size GPU + pinned-host cache for runtime inference state.

    Packs all fields of each entry into one 64B-aligned contiguous byte record
    so offloaded GPU <-> CPU transfers issue one contiguous PCIe burst per entry.
    Accepts any `{name: ((max_entries, ...), dtype)}` specification (such as
    paged KV cache entries, latent pages, or recurrent state buffers).
    """

    def __init__(
        self,
        specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        max_active: int = 64,
        device: torch.device | str = "cuda",
    ) -> None:
        max_entries, layout = _PackedLayout.from_entry_specs(specs)
        num_scratch = min(require_pos_int(max_active, "max_active"), max_entries)

        self.device = resolve_device(device)
        self._layout = layout
        self._max_entries = max_entries
        self._max_active = num_scratch
        self._min_vram_bytes, self._full_vram_bytes = _budget_bounds(
            max_entries, num_scratch, layout.entry_bytes
        )

        self._state: _LoadedState | None = None
        self._saved_host: torch.Tensor | None = None

    def _build_all_vram(self, source: torch.Tensor | None) -> _LoadedState:
        stride = self._layout.entry_bytes
        with torch.inference_mode(False):
            backing = torch.empty((self._max_entries + 1, stride), dtype=torch.uint8, device=self.device)
            dev_buf = backing[: self._max_entries]
            slot_map = torch.arange(self._max_entries, dtype=torch.int32, device=self.device)
            views = self._layout.make_views(dev_buf)
            _copy_if_live(dev_buf, source)
        return _LoadedState(
            dev_backing=backing,
            dev_buf=dev_buf,
            host_buf=None,
            slot_cache=None,
            views=views,
            slot_map=slot_map,
            vram_bytes=allocated_device_bytes((backing, slot_map)),
        )

    def _build_offloaded(
        self,
        num_resident: int,
        *,
        host_buf: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
    ) -> _LoadedState:
        stride = self._layout.entry_bytes
        with torch.inference_mode(False):
            dev_buf = torch.empty(
                (num_resident + self._max_active, stride), dtype=torch.uint8, device=self.device
            )
            if host_buf is None:
                host_buf = _alloc_host_buffer((self._max_entries, stride), self.device)
            slot_cache = SlotCache.empty(
                slabs=(TieredSlab(host=host_buf, device=dev_buf),),
                num_items=self._max_entries,
                num_resident=num_resident,
                num_scratch=self._max_active,
                policy="s3_fifo",
            )
            views = self._layout.make_views(dev_buf)
            _copy_if_live(host_buf, source)
        return _LoadedState(
            dev_backing=None,
            dev_buf=dev_buf,
            host_buf=host_buf,
            slot_cache=slot_cache,
            views=views,
            slot_map=slot_cache.item_to_slot,
            vram_bytes=allocated_device_bytes((dev_buf, *slot_cache.directory_tensors())),
        )

    def load(self, *, vram_bytes: int | None = None) -> Self:
        """Allocate VRAM (and pinned host RAM if `vram_bytes` requires offloading), restoring saved entries."""
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        num_resident: int | None = None
        if budget is not None and budget < self._full_vram_bytes:
            if budget < self._min_vram_bytes:
                raise ValueError(
                    f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                    f"max_active={self._max_active} scratch slots and directory metadata."
                )
            if self.device.type not in ("cuda", "meta"):
                raise ValueError(
                    f"Offloaded StateCache requires a CUDA/ROCm GPU or meta device; got {self.device}."
                )
            num_resident = _plan_resident_slots(
                max_entries=self._max_entries,
                num_scratch=self._max_active,
                entry_bytes=self._layout.entry_bytes,
                vram_bytes=budget,
            )

        st = self._state
        if st is None:
            self._state = (
                self._build_all_vram(self._saved_host)
                if num_resident is None
                else self._build_offloaded(num_resident, source=self._saved_host)
            )
            self._saved_host = None
            return self

        target_slots = self._max_entries if num_resident is None else num_resident + self._max_active
        if (st.slot_cache is None) is (num_resident is None) and int(st.dev_buf.shape[0]) == target_slots:
            return self

        sync_if_live_cuda(self.device, st.dev_buf)
        host_buf = st.host_buf
        if host_buf is None:
            with torch.inference_mode(False):
                host_buf = _alloc_host_buffer((self._max_entries, self._layout.entry_bytes), self.device)
                _copy_if_live(host_buf, st.dev_buf)

        self._state = None
        del st
        try:
            self._state = (
                self._build_all_vram(host_buf)
                if num_resident is None
                else self._build_offloaded(num_resident, host_buf=host_buf)
            )
        except BaseException as exc:
            with contextlib.suppress(BaseException):
                self._saved_host = _copy_to_pageable_cpu(host_buf)
            if exc.__traceback__ is not None and exc.__traceback__.tb_next is not None:
                traceback.clear_frames(exc.__traceback__.tb_next)
            del host_buf
            raise
        return self

    def _require_loaded(self, op: str) -> _LoadedState:
        if self._state is None:
            raise RuntimeError(f"StateCache is not loaded; call load() before {op}().")
        return self._state

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.slot_cache is not None

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_active(self) -> int:
        return self._max_active

    @property
    def entry_bytes(self) -> int:
        return self._layout.entry_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._min_vram_bytes

    @property
    def full_vram_bytes(self) -> int:
        return self._full_vram_bytes

    @property
    def vram_bytes(self) -> int:
        return 0 if self._state is None else self._state.vram_bytes

    @property
    def host_bytes(self) -> int:
        if self._state is not None:
            return 0 if self._state.host_buf is None else int(self._state.host_buf.nbytes)
        return 0 if self._saved_host is None else int(self._saved_host.nbytes)

    @property
    def num_vram_slots(self) -> int:
        return int(self._require_loaded("num_vram_slots").dev_buf.shape[0])

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        """Immutable zero-copy per-field GPU views indexed by physical slot."""
        st = self._require_loaded("views")
        if torch.compiler.is_compiling():
            buf = st.dev_buf if st.dev_backing is None else st.dev_backing[: self._max_entries]
            return self._layout.make_views(buf)
        return st.views

    @property
    def slot_map(self) -> torch.Tensor:
        """`[max_entries]` int32 GPU tensor mapping logical entry ID -> physical slot (`-1` if absent)."""
        return self._require_loaded("slot_map").slot_map

    def allocate_buffer(self, num_entries: int = 1) -> StateBuffer:
        """Allocate a packed GPU staging buffer matching this cache's layout for zero-copy `put()`."""
        self._require_loaded("allocate_buffer")
        count = require_pos_int(num_entries, "num_entries")
        with torch.inference_mode(False):
            buf = torch.empty((count, self._layout.entry_bytes), dtype=torch.uint8, device=self.device)
            return StateBuffer(buffer=buf, views=self._layout.make_views(buf))

    def _resolve_source_buffer(
        self, sources: StateBuffer | Mapping[str, torch.Tensor], num_entries: int
    ) -> torch.Tensor:
        expected = (num_entries, self._layout.entry_bytes)
        if isinstance(sources, StateBuffer):
            buf = sources.buffer
            if buf.device != self.device or buf.dtype is not torch.uint8 or tuple(buf.shape) != expected:
                raise ValueError(f"StateBuffer.buffer must be uint8 {expected} on {self.device}.")
            return buf
        if sources.keys() != self._layout.field_names:
            raise ValueError(
                f"sources keys {sorted(sources)} != cache fields {sorted(self._layout.field_names)}."
            )
        buf = torch.empty(expected, dtype=torch.uint8, device=self.device)
        dst_views = self._layout.make_views(buf)
        for f in self._layout.fields:
            src = sources[f.name]
            if (
                src.device != self.device
                or src.dtype is not f.dtype
                or tuple(src.shape) != (num_entries, *f.shape)
            ):
                raise ValueError(
                    f"source field {f.name!r} must be {f.dtype} {(num_entries, *f.shape)} on {self.device}."
                )
            dst_views[f.name].copy_(src)
        return buf

    def put(
        self,
        ids: torch.Tensor,
        sources: StateBuffer | Mapping[str, torch.Tensor],
        *,
        admit: bool = True,
    ) -> None:
        """Write finalized entries (GPU write-through `cache_put_` if offloaded, scatter if all-VRAM)."""
        st = self._require_loaded("put")
        require_bool(admit, "admit")
        validate_id_tensor(ids, self.device, "ids")
        num_put = int(ids.numel())
        src_buf = self._resolve_source_buffer(sources, num_put)
        if num_put == 0:
            return
        if st.slot_cache is not None:
            cache_put_(ids, st.slot_cache, sources=(src_buf,), admit=admit)
            return
        assert st.dev_backing is not None
        flat = ids.reshape(-1)
        safe = torch.where((flat >= 0) & (flat < self._max_entries), flat, self._max_entries).to(torch.int64)
        st.dev_backing.index_copy_(0, safe, src_buf)

    def fetch(self, ids: torch.Tensor) -> torch.Tensor:
        """Ensure needed entries (`<= max_active`) reside in VRAM and return GPU `int32` slot IDs."""
        st = self._require_loaded("fetch")
        validate_id_tensor(ids, self.device, "ids")
        if st.slot_cache is not None:
            return cache_fetch_(ids, st.slot_cache)
        return torch.where((ids >= 0) & (ids < self._max_entries), ids, -1).to(torch.int32)

    def reset(self) -> None:
        """Clear logical session state (resets active directory if loaded; discards saved CPU entries)."""
        if self._state is not None and self._state.slot_cache is not None:
            self._state.slot_cache.reset_()
        self._saved_host = None

    def unload(self, *, preserve: bool = False) -> None:
        """Free all VRAM and pinned-host buffers, optionally preserving live entries in pageable CPU RAM.

        When `preserve=False` (default), VRAM, pinned-host, and any previously saved CPU buffers
        are freed immediately with zero CPU allocation or copy (matching `ModelLoader.unload()`).
        When `preserve=True`, live entries are saved to pageable CPU RAM before freeing VRAM and
        pinned-host buffers, and a subsequent :meth:`load` restores them transparently into either
        all-VRAM or offloaded mode.
        """
        require_bool(preserve, "preserve")
        st = self._state
        if st is None:
            if not preserve:
                self._saved_host = None
            return
        sync_if_live_cuda(self.device, st.dev_buf)
        saved: torch.Tensor | None = None
        if preserve:
            source = st.host_buf if st.host_buf is not None else st.dev_buf
            saved = _copy_to_pageable_cpu(source)
        self._state = None
        self._saved_host = saved

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.unload()
