"""Format- and attention-agnostic read/write fixed-size paged GPU + pinned-host cache."""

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
from .host_store import resolve_device


@dataclass(frozen=True, slots=True)
class _PackedLayout:
    """Contiguous 64B-aligned byte layout for fixed-size multi-field pages."""

    fields: tuple[PackedField, ...]
    field_names: frozenset[str]
    record_stride: int

    @classmethod
    def from_page_specs(
        cls, specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]]
    ) -> tuple[int, Self]:
        if not specs:
            raise ValueError("specs must contain at least one field.")
        max_pages: int | None = None
        fields: list[PackedField] = []
        offset = 0
        for name, (raw_shape, dtype) in specs.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Field {name!r} dtype must be a torch.dtype; got {dtype!r}.")
            if not raw_shape:
                raise ValueError(f"Spec field {name!r} must have leading max_pages dim; got shape=().")
            lead = require_pos_int(raw_shape[0], f"Spec field {name!r} leading dim")
            if max_pages is None:
                max_pages = lead
            elif lead != max_pages:
                raise ValueError(
                    f"Spec field {name!r} leading dim ({lead}) != expected max_pages ({max_pages})."
                )
            shape = tuple(require_pos_int(d, f"Field {name!r} dim") for d in raw_shape[1:])
            nbytes = math.prod(shape) * dtype.itemsize
            fields.append(PackedField(name, dtype, shape, nbytes, offset))
            offset = align_up(offset + nbytes)
        assert max_pages is not None
        return max_pages, cls(tuple(fields), frozenset(f.name for f in fields), offset)

    def make_views(self, slab_u8: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({f.name: make_strided_view(slab_u8, f) for f in self.fields})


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


def _alloc_host_slab(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    if device.type == "meta":
        return torch.empty(shape, dtype=torch.uint8, device="meta")
    return torch.empty(shape, dtype=torch.uint8, pin_memory=True)


def _page_budget_bounds(max_pages: int, num_scratch: int, record_stride: int) -> tuple[int, int]:
    full = (max_pages + 1) * record_stride + max_pages * 4
    min_offload = num_scratch * record_stride + _slot_cache_dir_bytes(max_pages, 0, num_scratch)
    return min(min_offload, full), full


def _plan_resident_slots(
    *, max_pages: int, num_scratch: int, record_stride: int, vram_bytes: int
) -> int:
    lo, hi, best_r = 0, max_pages - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        needed = (mid + num_scratch) * record_stride + _slot_cache_dir_bytes(
            max_pages, mid, num_scratch
        )
        if needed <= vram_bytes:
            best_r, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best_r


@dataclass(frozen=True, slots=True)
class PageStaging:
    """Zero-copy packed GPU staging slab and per-field views for `PageCache.put()`."""

    slab: torch.Tensor
    views: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class _LoadedPageState:
    dev_backing: torch.Tensor | None
    dev_slab: torch.Tensor
    host_slab: torch.Tensor | None
    slot_cache: SlotCache | None
    views: Mapping[str, torch.Tensor]
    slot_map: torch.Tensor
    vram_bytes: int


class PageCache:
    """Read/write fixed-size paged cache backed by full VRAM or GPU-driven `SlotCache` (S3-FIFO).

    Packs all fields of each page into one 64B-aligned contiguous byte record (`TieredSlab`)
    so offloaded transfers issue one contiguous PCIe UVA burst per page. Accepts
    `piper_kernels` storage specs directly (e.g. `trellis_kv_storage_specs(max_pages, ...)`)
    or plain `{name: ((max_pages, ...), dtype)}` mappings with zero attention coupling.
    """

    def __init__(
        self,
        specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        max_active: int = 64,
        device: torch.device | str = "cuda",
    ) -> None:
        max_pages, layout = _PackedLayout.from_page_specs(specs)
        num_scratch = min(require_pos_int(max_active, "max_active"), max_pages)

        self.device = resolve_device(device)
        self._layout = layout
        self._max_pages = max_pages
        self._max_active = num_scratch
        self._min_vram_bytes, self._full_vram_bytes = _page_budget_bounds(
            max_pages, num_scratch, layout.record_stride
        )

        self._state: _LoadedPageState | None = None
        self._saved_host: torch.Tensor | None = None

    def _build_all_vram(self, source: torch.Tensor | None) -> _LoadedPageState:
        stride = self._layout.record_stride
        with torch.inference_mode(False):
            backing = torch.empty((self._max_pages + 1, stride), dtype=torch.uint8, device=self.device)
            dev_slab = backing[: self._max_pages]
            slot_map = torch.arange(self._max_pages, dtype=torch.int32, device=self.device)
            views = self._layout.make_views(dev_slab)
            _copy_if_live(dev_slab, source)
        return _LoadedPageState(
            dev_backing=backing,
            dev_slab=dev_slab,
            host_slab=None,
            slot_cache=None,
            views=views,
            slot_map=slot_map,
            vram_bytes=allocated_device_bytes((backing, slot_map)),
        )

    def _build_offloaded(
        self,
        num_resident: int,
        *,
        host_slab: torch.Tensor | None = None,
        source: torch.Tensor | None = None,
    ) -> _LoadedPageState:
        stride = self._layout.record_stride
        with torch.inference_mode(False):
            dev_slab = torch.empty(
                (num_resident + self._max_active, stride), dtype=torch.uint8, device=self.device
            )
            if host_slab is None:
                host_slab = _alloc_host_slab((self._max_pages, stride), self.device)
            slot_cache = SlotCache.empty(
                slabs=(TieredSlab(host=host_slab, device=dev_slab),),
                num_items=self._max_pages,
                num_resident=num_resident,
                num_scratch=self._max_active,
                policy="s3_fifo",
            )
            views = self._layout.make_views(dev_slab)
            _copy_if_live(host_slab, source)
        return _LoadedPageState(
            dev_backing=None,
            dev_slab=dev_slab,
            host_slab=host_slab,
            slot_cache=slot_cache,
            views=views,
            slot_map=slot_cache.item_to_slot,
            vram_bytes=allocated_device_bytes((dev_slab, *slot_cache.directory_tensors())),
        )

    def load(self, *, vram_bytes: int | None = None) -> Self:
        """Allocate VRAM (and pinned host RAM if `vram_bytes` requires offloading), restoring saved pages."""
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        num_resident: int | None = None
        if budget is not None and budget < self._full_vram_bytes:
            if budget < self._min_vram_bytes:
                raise ValueError(
                    f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                    f"max_active={self._max_active} scratch pages and directory metadata."
                )
            if self.device.type not in ("cuda", "meta"):
                raise ValueError(
                    f"Offloaded PageCache requires a CUDA/ROCm GPU or meta device; got {self.device}."
                )
            num_resident = _plan_resident_slots(
                max_pages=self._max_pages,
                num_scratch=self._max_active,
                record_stride=self._layout.record_stride,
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

        target_slots = self._max_pages if num_resident is None else num_resident + self._max_active
        if (st.slot_cache is None) is (num_resident is None) and int(st.dev_slab.shape[0]) == target_slots:
            return self

        sync_if_live_cuda(self.device, st.dev_slab)
        host_slab = st.host_slab
        if host_slab is None:
            with torch.inference_mode(False):
                host_slab = _alloc_host_slab((self._max_pages, self._layout.record_stride), self.device)
                _copy_if_live(host_slab, st.dev_slab)

        self._state = None
        del st
        try:
            self._state = (
                self._build_all_vram(host_slab)
                if num_resident is None
                else self._build_offloaded(num_resident, host_slab=host_slab)
            )
        except BaseException as exc:
            with contextlib.suppress(BaseException):
                self._saved_host = _copy_to_pageable_cpu(host_slab)
            if exc.__traceback__ is not None and exc.__traceback__.tb_next is not None:
                traceback.clear_frames(exc.__traceback__.tb_next)
            del host_slab
            raise
        return self

    def _require_loaded(self, op: str) -> _LoadedPageState:
        if self._state is None:
            raise RuntimeError(f"PageCache is not loaded; call load() before {op}().")
        return self._state

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.slot_cache is not None

    @property
    def max_pages(self) -> int:
        return self._max_pages

    @property
    def max_active(self) -> int:
        return self._max_active

    @property
    def record_stride(self) -> int:
        return self._layout.record_stride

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
            return 0 if self._state.host_slab is None else int(self._state.host_slab.nbytes)
        return 0 if self._saved_host is None else int(self._saved_host.nbytes)

    @property
    def num_vram_slots(self) -> int:
        return int(self._require_loaded("num_vram_slots").dev_slab.shape[0])

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        """Immutable zero-copy per-field GPU views indexed by physical slot."""
        st = self._require_loaded("views")
        if torch.compiler.is_compiling():
            slab = st.dev_slab if st.dev_backing is None else st.dev_backing[: self._max_pages]
            return self._layout.make_views(slab)
        return st.views

    @property
    def slot_map(self) -> torch.Tensor:
        """`[max_pages]` int32 GPU tensor mapping logical page ID -> physical slot (`-1` if absent)."""
        return self._require_loaded("slot_map").slot_map

    def allocate_staging(self, num_pages: int = 1) -> PageStaging:
        """Allocate a packed GPU staging buffer matching this cache's layout for zero-copy `put()`."""
        self._require_loaded("allocate_staging")
        count = require_pos_int(num_pages, "num_pages")
        with torch.inference_mode(False):
            slab = torch.empty((count, self._layout.record_stride), dtype=torch.uint8, device=self.device)
            return PageStaging(slab=slab, views=self._layout.make_views(slab))

    def _resolve_source_slab(
        self, sources: PageStaging | Mapping[str, torch.Tensor], num_pages: int
    ) -> torch.Tensor:
        expected = (num_pages, self._layout.record_stride)
        if isinstance(sources, PageStaging):
            slab = sources.slab
            if slab.device != self.device or slab.dtype is not torch.uint8 or tuple(slab.shape) != expected:
                raise ValueError(f"PageStaging slab must be uint8 {expected} on {self.device}.")
            return slab
        if sources.keys() != self._layout.field_names:
            raise ValueError(
                f"sources keys {sorted(sources)} != cache fields {sorted(self._layout.field_names)}."
            )
        buf = torch.empty(expected, dtype=torch.uint8, device=self.device)
        dst_views = self._layout.make_views(buf)
        for f in self._layout.fields:
            src = sources[f.name]
            if src.device != self.device or src.dtype is not f.dtype or tuple(src.shape) != (num_pages, *f.shape):
                raise ValueError(
                    f"source field {f.name!r} must be {f.dtype} {(num_pages, *f.shape)} on {self.device}."
                )
            dst_views[f.name].copy_(src)
        return buf

    def put(
        self,
        page_ids: torch.Tensor,
        sources: PageStaging | Mapping[str, torch.Tensor],
        *,
        admit: bool = True,
    ) -> None:
        """Write finalized pages (GPU write-through `cache_put_` if offloaded, scatter if all-VRAM)."""
        st = self._require_loaded("put")
        require_bool(admit, "admit")
        validate_id_tensor(page_ids, self.device, "page_ids")
        num_put = int(page_ids.numel())
        src_slab = self._resolve_source_slab(sources, num_put)
        if num_put == 0:
            return
        if st.slot_cache is not None:
            cache_put_(page_ids, st.slot_cache, sources=(src_slab,), admit=admit)
            return
        assert st.dev_backing is not None
        flat = page_ids.reshape(-1)
        safe = torch.where((flat >= 0) & (flat < self._max_pages), flat, self._max_pages).to(torch.int64)
        st.dev_backing.index_copy_(0, safe, src_slab)

    def fetch(self, page_ids: torch.Tensor) -> torch.Tensor:
        """Ensure needed pages (`<= max_active`) reside in VRAM and return GPU `int32` slot IDs."""
        st = self._require_loaded("fetch")
        validate_id_tensor(page_ids, self.device, "page_ids")
        if st.slot_cache is not None:
            return cache_fetch_(page_ids, st.slot_cache)
        return torch.where((page_ids >= 0) & (page_ids < self._max_pages), page_ids, -1).to(torch.int32)

    def reset(self) -> None:
        """Clear logical session state (resets active directory if loaded; discards saved CPU pages)."""
        if self._state is not None and self._state.slot_cache is not None:
            self._state.slot_cache.reset_()
        self._saved_host = None

    def unload(self, *, preserve: bool = False) -> None:
        """Free all VRAM and pinned-host buffers, optionally preserving live pages in pageable CPU RAM.

        When `preserve=False` (default), VRAM, pinned-host, and any previously saved CPU buffers
        are freed immediately with zero CPU allocation or copy (matching `ModelLoader.unload()`).
        When `preserve=True`, live pages are saved to pageable CPU RAM before freeing VRAM and
        pinned-host slabs, and a subsequent :meth:`load` restores them transparently into either
        all-VRAM or offloaded mode.
        """
        require_bool(preserve, "preserve")
        st = self._state
        if st is None:
            if not preserve:
                self._saved_host = None
            return
        sync_if_live_cuda(self.device, st.dev_slab)
        saved: torch.Tensor | None = None
        if preserve:
            source = st.host_slab if st.host_slab is not None else st.dev_slab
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
