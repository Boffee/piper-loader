"""Format- and attention-agnostic read/write fixed-size paged GPU + pinned-host cache."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from piper_kernels.cache import SlotCache, TieredSlab, cache_fetch_, cache_put_

from ._packing import (
    PackedLayout,
    alloc_host_slab,
    allocated_device_bytes,
    identity_fetch,
    require_bool,
    require_nonneg_int,
    require_pos_int,
    slot_cache_dir_bytes,
    sync_if_live_cuda,
    validate_id_tensor,
)
from .host_store import resolve_device


def _extract_page_specs(
    specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
) -> tuple[int, PackedLayout]:
    if not specs:
        raise ValueError("specs must contain at least one field.")
    max_pages: int | None = None
    per_page: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for name, (shape, dtype) in specs.items():
        if not shape:
            raise ValueError(f"Spec field {name!r} must have leading max_pages dim; got shape=().")
        lead = require_pos_int(shape[0], f"Spec field {name!r} leading dim")
        if max_pages is None:
            max_pages = lead
        elif lead != max_pages:
            raise ValueError(
                f"Spec field {name!r} leading dim ({lead}) != expected max_pages ({max_pages})."
            )
        per_page[name] = (tuple(shape[1:]), dtype)
    assert max_pages is not None
    return max_pages, PackedLayout.from_item_specs(per_page)


def _page_budget_bounds(max_pages: int, num_scratch: int, record_stride: int) -> tuple[int, int]:
    full = (max_pages + 1) * record_stride + max_pages * 4
    min_offload = num_scratch * record_stride + slot_cache_dir_bytes(
        max_pages, 0, num_scratch, "inclusive", "s3_fifo"
    )
    return min(min_offload, full), full


def _plan_resident_slots(
    *, max_pages: int, num_scratch: int, record_stride: int, vram_bytes: int
) -> tuple[int, int]:
    min_bytes = num_scratch * record_stride + slot_cache_dir_bytes(
        max_pages, 0, num_scratch, "inclusive", "s3_fifo"
    )
    if vram_bytes < min_bytes:
        raise ValueError(
            f"vram_bytes ({vram_bytes}) is below minimum required ({min_bytes}) for "
            f"max_active={num_scratch} scratch pages and directory metadata."
        )
    lo, hi, best_r, best_bytes = 0, max_pages - 1, 0, min_bytes
    while lo <= hi:
        mid = (lo + hi) // 2
        needed = (mid + num_scratch) * record_stride + slot_cache_dir_bytes(
            max_pages, mid, num_scratch, "inclusive", "s3_fifo"
        )
        if needed <= vram_bytes:
            best_r, best_bytes, lo = mid, needed, mid + 1
        else:
            hi = mid - 1
    return best_r, best_bytes


@dataclass(frozen=True, slots=True)
class PageStaging:
    """Zero-copy packed GPU staging slab and per-field views for `PageCache.put()`."""

    slab: torch.Tensor
    views: Mapping[str, torch.Tensor]


class PageCache:
    """Read/write fixed-size paged cache backed by full VRAM or GPU-driven `SlotCache` (S3-FIFO).

    Packs all fields of each page into one 64B-aligned contiguous byte record (`TieredSlab`)
    so offloaded transfers issue one contiguous PCIe UVA burst per page. Accepts
    `piper_kernels` storage specs directly (e.g. `trellis_kv_storage_specs(max_pages, ...)`)
    or plain `{name: ((max_pages, ...), dtype)}` mappings with zero attention coupling.
    """

    @staticmethod
    def budget_bounds(
        specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]], *, max_active: int = 64
    ) -> tuple[int, int]:
        """Return `(min_vram_bytes, full_vram_bytes)` for `split_vram_budget()` without allocating."""
        max_pages, layout = _extract_page_specs(specs)
        num_scratch = min(require_pos_int(max_active, "max_active"), max_pages)
        return _page_budget_bounds(max_pages, num_scratch, layout.record_stride)

    def __init__(
        self,
        specs: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        max_active: int = 64,
        vram_bytes: int | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        max_pages, layout = _extract_page_specs(specs)
        num_scratch = min(require_pos_int(max_active, "max_active"), max_pages)
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")

        self.device = resolve_device(device)
        self._layout = layout
        self._max_pages = max_pages
        self._max_active = num_scratch
        self._min_vram_bytes, self._full_vram_bytes = _page_budget_bounds(
            max_pages, num_scratch, layout.record_stride
        )

        self._dev_backing: torch.Tensor | None = None
        self._dev_slab: torch.Tensor | None = None
        self._host_slab: torch.Tensor | None = None
        self._cache: SlotCache | None = None
        self._views: Mapping[str, torch.Tensor] | None = None
        self._slot_map: torch.Tensor | None = None
        self._vram_bytes = 0
        self._host_bytes = 0
        self._loaded = False

        self._allocate(budget)

    def _allocate(self, budget: int | None) -> None:
        stride = self._layout.record_stride
        if budget is None or budget >= self._full_vram_bytes:
            with torch.inference_mode(False):
                backing = torch.empty((self._max_pages + 1, stride), dtype=torch.uint8, device=self.device)
                dev_slab = backing[: self._max_pages]
                slot_map = torch.arange(self._max_pages, dtype=torch.int32, device=self.device)
                views = self._layout.make_views(dev_slab)
            self._dev_backing, self._dev_slab, self._views, self._slot_map = (
                backing,
                dev_slab,
                views,
                slot_map,
            )
            self._vram_bytes = allocated_device_bytes((backing, slot_map))
            self._loaded = True
            return

        if budget < self._min_vram_bytes:
            raise ValueError(
                f"vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                f"max_active={self._max_active} scratch pages and directory metadata."
            )
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded PageCache requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )
        num_resident, _ = _plan_resident_slots(
            max_pages=self._max_pages,
            num_scratch=self._max_active,
            record_stride=stride,
            vram_bytes=budget,
        )
        with torch.inference_mode(False):
            host_slab = alloc_host_slab((self._max_pages, stride), self.device)
            dev_slab = torch.empty(
                (num_resident + self._max_active, stride), dtype=torch.uint8, device=self.device
            )
            slot_cache = SlotCache.empty(
                slabs=(TieredSlab(host=host_slab, device=dev_slab),),
                num_items=self._max_pages,
                num_resident=num_resident,
                num_scratch=self._max_active,
                mode="inclusive",
                policy="s3_fifo",
            )
            views = self._layout.make_views(dev_slab)
        self._host_slab, self._dev_slab, self._cache = host_slab, dev_slab, slot_cache
        self._views, self._slot_map = views, slot_cache.item_to_slot
        self._vram_bytes = allocated_device_bytes((dev_slab,), (slot_cache,))
        self._host_bytes, self._loaded = int(host_slab.nbytes), True

    def _require_loaded(self, op: str) -> None:
        if not self._loaded:
            raise RuntimeError(f"PageCache is unloaded; cannot call {op}().")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_offloaded(self) -> bool:
        return self._cache is not None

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
        return self._vram_bytes

    @property
    def host_bytes(self) -> int:
        return self._host_bytes

    @property
    def num_vram_slots(self) -> int:
        self._require_loaded("num_vram_slots")
        assert self._dev_slab is not None
        return int(self._dev_slab.shape[0])

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        """Immutable zero-copy per-field GPU views indexed by physical slot."""
        self._require_loaded("views")
        if torch.compiler.is_compiling():
            slab = self._dev_slab if self._cache is not None else self._dev_backing[: self._max_pages]  # type: ignore[index]
            assert slab is not None
            return self._layout.make_views(slab)
        assert self._views is not None
        return self._views

    @property
    def slot_map(self) -> torch.Tensor:
        """`[max_pages]` int32 GPU tensor mapping logical page ID -> physical slot (`-1` if absent)."""
        self._require_loaded("slot_map")
        assert self._slot_map is not None
        return self._slot_map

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
        if sources.keys() != self._layout.field_by_name.keys():
            raise ValueError(
                f"sources keys {sorted(sources)} != cache fields {sorted(self._layout.field_by_name)}."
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
        self._require_loaded("put")
        require_bool(admit, "admit")
        validate_id_tensor(page_ids, self.device, "page_ids")
        num_put = int(page_ids.numel())
        src_slab = self._resolve_source_slab(sources, num_put)
        if num_put == 0:
            return
        if self._cache is not None:
            cache_put_(page_ids, self._cache, sources=(src_slab,), admit=admit)
            return
        assert self._dev_backing is not None
        flat = page_ids.reshape(-1)
        safe = torch.where((flat >= 0) & (flat < self._max_pages), flat, self._max_pages).to(torch.int64)
        self._dev_backing.index_copy_(0, safe, src_slab)

    def fetch(self, page_ids: torch.Tensor) -> torch.Tensor:
        """Ensure needed pages (`<= max_active`) reside in VRAM and return GPU `int32` slot IDs."""
        self._require_loaded("fetch")
        validate_id_tensor(page_ids, self.device, "page_ids")
        if self._cache is not None:
            return cache_fetch_(page_ids, self._cache)
        return identity_fetch(page_ids, self._max_pages)

    def reset(self) -> None:
        """Reset session cache directory state (no-op if all-VRAM)."""
        self._require_loaded("reset")
        if self._cache is not None:
            self._cache.reset_()

    def unload(self) -> None:
        """Synchronize device (if live GPU) and free all GPU and pinned-host buffers."""
        if not self._loaded:
            return
        sync_if_live_cuda(self.device, self._dev_slab)
        self._dev_backing = self._dev_slab = self._host_slab = self._cache = self._views = self._slot_map = None
        self._vram_bytes = self._host_bytes = 0
        self._loaded = False
