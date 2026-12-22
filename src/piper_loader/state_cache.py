"""Exclusive read/write fixed-size GPU + `HostStore` runtime state cache."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Self

import torch
from piper_kernels.cache import (
    SlotDirectory,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_put_,
    slot_directory_storage_specs,
)

from . import _core
from ._packing import (
    PackedField,
    align_up,
    allocated_device_bytes,
    make_strided_view,
    require_bool,
    require_int,
    require_nonneg_int,
    require_pos_int,
    sync_if_live_cuda,
    validate_id_tensor,
)
from ._staging import MailboxHandle, mailbox_max_items, mailbox_vram_bytes
from .host_store import HostStore, resolve_device

_INT32_MAX = (1 << 31) - 1
_SAVE_BATCH_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _PackedLayout:
    """Contiguous 64B-aligned byte layout for fixed-size multi-field entries."""

    fields: tuple[PackedField, ...]
    field_names: frozenset[str]
    entry_bytes: int

    @classmethod
    def from_entry_fields(
        cls, entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]]
    ) -> Self:
        if not isinstance(entry_fields, Mapping):
            raise TypeError(
                f"entry_fields must be a Mapping; got {type(entry_fields).__name__}."
            )
        if not entry_fields:
            raise ValueError("entry_fields must contain at least one field.")
        fields: list[PackedField] = []
        offset = 0
        for name, field in entry_fields.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Field name must be a non-empty str; got {name!r}.")
            if not isinstance(field, tuple) or len(field) != 2:
                got = f"{len(field)}-tuple" if isinstance(field, tuple) else type(field).__name__
                raise TypeError(f"Field {name!r} must be a (shape, dtype) 2-tuple; got {got}.")
            raw_shape, dtype = field
            if isinstance(raw_shape, (str, bytes, bytearray, memoryview)) or not isinstance(
                raw_shape, Sequence
            ):
                raise TypeError(
                    f"Field {name!r} shape must be a Sequence of positive ints; got {type(raw_shape).__name__}."
                )
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Field {name!r} dtype must be a torch.dtype; got {dtype!r}.")
            shape = tuple(require_pos_int(d, f"Field {name!r} dim") for d in raw_shape)
            field_bytes = math.prod(shape) * dtype.itemsize
            fields.append(PackedField(name, dtype, shape, field_bytes, offset))
            offset = align_up(offset + field_bytes)
        return cls(tuple(fields), frozenset(f.name for f in fields), offset)

    def make_views(self, buf_u8: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({f.name: make_strided_view(buf_u8, f) for f in self.fields})


def _slot_dir_bytes(num_items: int, num_resident: int, num_scratch: int) -> int:
    specs = slot_directory_storage_specs(
        num_items=num_items, num_resident=num_resident, num_scratch=num_scratch, policy="s3_fifo"
    )
    dir_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())
    return dir_bytes + mailbox_vram_bytes(mailbox_max_items(num_scratch), 1)


def _is_live_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type != "meta" and type(tensor) is torch.Tensor


def _iter_contiguous_runs(indices: Sequence[int]) -> Iterator[tuple[int, int, int]]:
    """Yield `(start_pos, end_pos, start_idx)` for maximal contiguous index runs."""
    n = len(indices)
    pos = 0
    while pos < n:
        idx0 = indices[pos]
        end = pos + 1
        while end < n and indices[end] == idx0 + (end - pos):
            end += 1
        yield pos, end, idx0
        pos = end


def _normalize_delete_ids(
    ids: Sequence[int] | torch.Tensor, max_entries: int, device: torch.device
) -> torch.Tensor | list[int] | None:
    if isinstance(ids, torch.Tensor):
        validate_id_tensor(ids, device, "ids")
        flat = ids.reshape(-1)
        return None if flat.numel() == 0 else flat
    if isinstance(ids, (str, bytes, bytearray, memoryview)) or not isinstance(ids, Sequence):
        raise TypeError(f"ids must be a Sequence[int] or torch.Tensor; got {type(ids).__name__}.")
    out: list[int] = []
    for idx, elem in enumerate(ids):
        val = require_int(elem, f"ids[{idx}]")
        if val < 0 or val >= max_entries:
            raise ValueError(f"ids[{idx}]={val} out of range [0, {max_entries}).")
        out.append(val)
    return out or None


def _budget_bounds(max_entries: int, num_scratch: int, entry_bytes: int) -> tuple[int, int]:
    full = (max_entries + 1) * entry_bytes + max_entries * 4 + (max_entries + 1)
    min_offload = num_scratch * entry_bytes + _slot_dir_bytes(max_entries, 0, num_scratch)
    return min(min_offload, full), full


def _plan_resident_slots(
    *, max_entries: int, num_scratch: int, entry_bytes: int, max_vram_bytes: int
) -> int:
    lo, hi, best_r = 0, max_entries - num_scratch, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        needed = (mid + num_scratch) * entry_bytes + _slot_dir_bytes(
            max_entries, mid, num_scratch
        )
        if needed <= max_vram_bytes:
            best_r, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best_r


@dataclass(frozen=True)
class StateBuffer:
    """Zero-copy packed GPU staging buffer and per-field views for `StateCache.put()`."""

    buffer: torch.Tensor
    views: Mapping[str, torch.Tensor]


@dataclass(frozen=True)
class _LoadedState:
    dev_backing: torch.Tensor | None
    dev_buf: torch.Tensor
    written_mask: torch.Tensor | None
    directory: SlotDirectory | None
    mb: MailboxHandle | None
    tag: int
    views: Mapping[str, torch.Tensor]
    slot_map: torch.Tensor
    vram_bytes: int


class StateCache:
    """Exclusive read/write fixed-size VRAM + `HostStore` cache for runtime inference state.

    Every live logical entry resides in **either** VRAM **or** the shared :class:`HostStore`
    (never both):

    - All-VRAM mode (`max_vram_bytes=None` or `>= full_vram_bytes`) holds all entries in VRAM
      with 0 bytes in `HostStore`.
    - Offloaded mode uses `SlotDirectory(policy="s3_fifo")` + `HostMailbox` +
      `cache_exchange_slabs_` so 0-miss hits perform zero CPU wakeups, evictions spill
      directly into `HostStore` (sharing `pinned <-> pageable` RAM with weights), and
      promoted entries delete their `HostStore` copies immediately on `done_seq`.
    - `unload(preserve=True)` streams only occupied VRAM entries into cooled `HostStore`
      entries in bounded batches (~1x peak host RAM), letting active weights of another
      model demote preserved state `pinned -> pageable` without ever dropping live state.
    - `close()` (also invoked on `with` exit) frees VRAM, `HostMailbox`, and `HostStore`
      entries and permanently marks the cache closed (idempotent).
    """

    def __init__(
        self,
        entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        max_entries: int,
        store: HostStore,
        max_active: int = 64,
        device: torch.device | str = "cuda",
    ) -> None:
        if not isinstance(store, HostStore):
            raise TypeError(f"store must be a HostStore; got {type(store).__name__}.")
        max_entries = require_pos_int(max_entries, "max_entries")
        if max_entries > _INT32_MAX:
            raise ValueError(f"max_entries must be <= {_INT32_MAX}; got {max_entries}.")
        layout = _PackedLayout.from_entry_fields(entry_fields)
        num_scratch = min(require_pos_int(max_active, "max_active"), max_entries)

        self.store = store
        self.device = resolve_device(device)
        if store.runtime.backend == "fake" and self.device.type == "cuda":
            raise ValueError(
                f"StateCache cannot target CUDA/HIP device {self.device} on a fake HostStore."
            )
        self._layout = layout
        self._max_entries = max_entries
        self._max_active = num_scratch
        self._min_vram_bytes, self._full_vram_bytes = _budget_bounds(
            max_entries, num_scratch, layout.entry_bytes
        )
        # Rust RAII map deterministically deletes owned HostStore state entries on Drop.
        self._state_map = _core.HostStateMap(store._raw, max_entries, layout.entry_bytes)
        self._state: _LoadedState | None = None
        self._closed = False

    @staticmethod
    def entry_bytes_for(
        entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
    ) -> int:
        """Return exact 64B-aligned packed bytes per entry for `entry_fields` without a `HostStore`."""
        return _PackedLayout.from_entry_fields(entry_fields).entry_bytes

    def _batch_entries(self) -> int:
        return max(1, _SAVE_BATCH_BYTES // self._layout.entry_bytes)

    def _drain_state(self, st: _LoadedState) -> None:
        if st.mb is not None:
            st.mb.drain()
        else:
            sync_if_live_cuda(self.device, st.dev_buf)

    def _save_slots_to_host(
        self,
        dev_buf: torch.Tensor,
        slot_entry_pairs: Sequence[tuple[int, int]],
        *,
        cooled: bool,
    ) -> None:
        """Stream `(physical_slot, logical_entry_id)` entries from `dev_buf` into `HostStore`."""
        if not slot_entry_pairs or not _is_live_tensor(dev_buf):
            return
        stride_bytes = self._layout.entry_bytes
        batch_k = min(len(slot_entry_pairs), self._batch_entries())
        newly_inserted: list[int] = []
        try:
            with torch.inference_mode(False):
                stage_cpu = torch.empty((batch_k, stride_bytes), dtype=torch.uint8, device="cpu")
                for start in range(0, len(slot_entry_pairs), batch_k):
                    batch = slot_entry_pairs[start : start + batch_k]
                    slots = [s for s, _ in batch]
                    entry_ids = [eid for _, eid in batch]
                    n = len(batch)
                    # Copy contiguous physical-slot runs with zero extra GPU allocations.
                    for pos, end, s0 in _iter_contiguous_runs(slots):
                        stage_cpu[pos:end].copy_(
                            dev_buf[s0 : s0 + (end - pos)], non_blocking=False
                        )
                    inserted = self._state_map.put_batch_ptr(
                        entry_ids, int(stage_cpu.data_ptr()), n * stride_bytes, cooled=cooled
                    )
                    newly_inserted.extend(inserted)
        except BaseException:
            if newly_inserted:
                with contextlib.suppress(BaseException):
                    self._state_map.delete(newly_inserted)
            raise

    def _restore_host_into_all_vram(
        self,
        dev_buf: torch.Tensor,
        written_mask: torch.Tensor,
    ) -> None:
        """Stream all preserved `HostStore` entries into `dev_buf`, clearing host state only on success."""
        if not _is_live_tensor(dev_buf):
            return
        live_ids = self._state_map.live_ids()
        if not live_ids:
            return
        stride_bytes = self._layout.entry_bytes
        batch_k = min(len(live_ids), self._batch_entries())
        with torch.inference_mode(False):
            stage_cpu = torch.zeros((batch_k, stride_bytes), dtype=torch.uint8, device="cpu")
            for start in range(0, len(live_ids), batch_k):
                entry_ids = live_ids[start : start + batch_k]
                n = len(entry_ids)
                self._state_map.read_batch_ptr(entry_ids, int(stage_cpu.data_ptr()), n * stride_bytes)
                # Copy contiguous logical-ID runs with zero extra GPU allocations.
                for pos, end, id0 in _iter_contiguous_runs(entry_ids):
                    dev_buf[id0 : id0 + (end - pos)].copy_(stage_cpu[pos:end], non_blocking=False)
                    written_mask[id0 : id0 + (end - pos)].fill_(1)
        self._state_map.clear()

    def _collect_occupied_pairs(self, st: _LoadedState) -> list[tuple[int, int]]:
        if not _is_live_tensor(st.dev_buf):
            return []
        if st.directory is not None:
            s2i = st.directory.slot_to_item.detach().cpu().tolist()
            return [(slot, int(item_id)) for slot, item_id in enumerate(s2i) if int(item_id) >= 0]
        assert st.written_mask is not None
        mask = st.written_mask[: self._max_entries].detach().cpu().tolist()
        return [(i, i) for i, flag in enumerate(mask) if flag]

    def _build_all_vram(self) -> _LoadedState:
        stride_bytes = self._layout.entry_bytes
        with torch.inference_mode(False):
            backing = torch.empty(
                (self._max_entries + 1, stride_bytes), dtype=torch.uint8, device=self.device
            )
            dev_buf = backing[: self._max_entries]
            written_mask = torch.zeros(
                (self._max_entries + 1,), dtype=torch.uint8, device=self.device
            )
            slot_map = torch.arange(self._max_entries, dtype=torch.int32, device=self.device)
            views = self._layout.make_views(dev_buf)
            self._restore_host_into_all_vram(dev_buf, written_mask)
        self._state_map.set_pinned_reservation(0)
        return _LoadedState(
            dev_backing=backing,
            dev_buf=dev_buf,
            written_mask=written_mask,
            directory=None,
            mb=None,
            tag=0,
            views=views,
            slot_map=slot_map,
            vram_bytes=allocated_device_bytes((backing, slot_map, written_mask)),
        )

    def _build_offloaded(self, num_resident: int) -> _LoadedState:
        stride_bytes = self._layout.entry_bytes
        mb_max_items = mailbox_max_items(self._max_active)
        with torch.inference_mode(False):
            dev_buf = torch.empty(
                (num_resident + self._max_active, stride_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            directory = SlotDirectory.empty(
                num_items=self._max_entries,
                num_resident=num_resident,
                num_scratch=self._max_active,
                policy="s3_fifo",
                device=self.device,
            )
            views = self._layout.make_views(dev_buf)
        mb = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_items=mb_max_items,
            max_slabs=1,
            max_slab_bytes=(stride_bytes,),
            max_bounce_items=mb_max_items,
            enable_evict=True,
        )
        tag = 0
        try:
            if mb.stager is not None:
                tag = mb.stager.register_exclusive_state(
                    self._state_map,
                    (dev_buf, *directory.directory_tensors(), self._state_map),
                )
            if _is_live_tensor(dev_buf):
                self._state_map.set_pinned_reservation(self._max_entries)
                sync_if_live_cuda(self.device, dev_buf)
        except BaseException:
            self._state_map.set_pinned_reservation(0)
            with contextlib.suppress(BaseException):
                mb.close()
            raise
        vram_bytes = (
            allocated_device_bytes((dev_buf, *directory.directory_tensors())) + mb.vram_bytes
        )
        return _LoadedState(
            dev_backing=None,
            dev_buf=dev_buf,
            written_mask=None,
            directory=directory,
            mb=mb,
            tag=tag,
            views=views,
            slot_map=directory.item_to_slot,
            vram_bytes=vram_bytes,
        )

    def load(self, *, max_vram_bytes: int | None = None) -> Self:
        """Allocate VRAM (and `HostMailbox` if offloaded), restoring any preserved `HostStore` entries."""
        self._require_open("load")
        budget = (
            None
            if max_vram_bytes is None
            else require_nonneg_int(max_vram_bytes, "max_vram_bytes")
        )
        num_resident: int | None = None
        if budget is not None and budget < self._full_vram_bytes:
            if budget < self._min_vram_bytes:
                raise ValueError(
                    f"max_vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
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
                max_vram_bytes=budget,
            )

        st = self._state
        if st is None:
            self._state = (
                self._build_all_vram()
                if num_resident is None
                else self._build_offloaded(num_resident)
            )
            return self

        target_slots = (
            self._max_entries if num_resident is None else num_resident + self._max_active
        )
        if (st.directory is None) is (num_resident is None) and int(st.dev_buf.shape[0]) == target_slots:
            return self

        # Live resize: drain GPU + worker post-done cleanup, save only occupied VRAM slots into
        # HostStore, close old mailbox & release old VRAM before allocating new VRAM (~1x RAM/VRAM).
        self._drain_state(st)
        occupied = self._collect_occupied_pairs(st)
        self._save_slots_to_host(st.dev_buf, occupied, cooled=False)
        self._detach_state(st)
        del st

        # On VRAM OOM during new allocation, live entries remain safely preserved in HostStore!
        self._state = (
            self._build_all_vram()
            if num_resident is None
            else self._build_offloaded(num_resident)
        )
        return self

    def _require_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(f"StateCache is closed; cannot call {op}().")

    def _require_loaded(self, op: str) -> _LoadedState:
        self._require_open(op)
        if self._state is None:
            raise RuntimeError(f"StateCache is not loaded; call load() before {op}().")
        return self._state

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.directory is not None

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
    def ram_bytes(self) -> int:
        """Exact logical host bytes currently held in `HostStore` for this `StateCache`."""
        return self._state_map.ram_bytes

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
            buf = torch.empty(
                (count, self._layout.entry_bytes), dtype=torch.uint8, device=self.device
            )
            return StateBuffer(buffer=buf, views=self._layout.make_views(buf))

    def _resolve_source_buffer(
        self, sources: StateBuffer | Mapping[str, torch.Tensor], num_entries: int
    ) -> torch.Tensor:
        expected = (num_entries, self._layout.entry_bytes)
        if isinstance(sources, StateBuffer):
            buf = sources.buffer
            if (
                not isinstance(buf, torch.Tensor)
                or buf.device != self.device
                or buf.dtype is not torch.uint8
                or tuple(buf.shape) != expected
            ):
                raise ValueError(f"StateBuffer.buffer must be uint8 {expected} on {self.device}.")
            return buf
        if not isinstance(sources, Mapping):
            raise TypeError(
                f"sources must be a StateBuffer or Mapping[str, torch.Tensor]; got {type(sources).__name__}."
            )
        if sources.keys() != self._layout.field_names:
            raise ValueError(
                f"sources keys {sorted(sources)} != cache fields {sorted(self._layout.field_names)}."
            )
        buf = torch.empty(expected, dtype=torch.uint8, device=self.device)
        dst_views = self._layout.make_views(buf)
        for f in self._layout.fields:
            src = sources[f.name]
            if not isinstance(src, torch.Tensor):
                raise TypeError(
                    f"source field {f.name!r} must be a torch.Tensor; got {type(src).__name__}."
                )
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
        """Write finalized entries (exclusive S3-FIFO + `HostMailbox` if offloaded, scatter if all-VRAM).

        Logical IDs are expected to be freshly allocated or reclaimed via `delete()` (or
        `reset()`); overwriting an already-evicted host-resident ID with `admit=True` without
        calling `delete()` first preserves correctness but retains its prior host entry until
        re-evicted, `delete()`, `unload()`, or `reset()`.
        """
        st = self._require_loaded("put")
        require_bool(admit, "admit")
        validate_id_tensor(ids, self.device, "ids")
        num_put = int(ids.numel())
        src_buf = self._resolve_source_buffer(sources, num_put)
        if num_put == 0:
            return
        if st.directory is not None:
            assert st.mb is not None
            assert st.mb.mailbox is not None
            if not torch.compiler.is_compiling():
                st.mb.check_error()
            plan = cache_plan_put_(ids, st.directory, admit=admit)
            cache_exchange_slabs_(
                (st.dev_buf,),
                st.mb.mailbox,
                plan=plan,
                put_sources=(src_buf,),
                tag=st.tag,
            )
            return
        assert st.dev_backing is not None
        assert st.written_mask is not None
        flat = ids.reshape(-1)
        safe = torch.where(
            (flat >= 0) & (flat < self._max_entries), flat, self._max_entries
        ).to(torch.int64)
        st.dev_backing.index_copy_(0, safe, src_buf)
        st.written_mask.index_fill_(0, safe, 1)

    def fetch(self, ids: torch.Tensor) -> torch.Tensor:
        """Ensure needed entries (`<= max_active`) reside in VRAM and return GPU `int32` slot IDs."""
        st = self._require_loaded("fetch")
        validate_id_tensor(ids, self.device, "ids")
        if st.directory is not None:
            assert st.mb is not None
            assert st.mb.mailbox is not None
            if not torch.compiler.is_compiling():
                st.mb.check_error()
            plan = cache_plan_fetch_(ids, st.directory, record_evictions=True)
            assert plan.slot_ids is not None
            cache_exchange_slabs_(
                (st.dev_buf,),
                st.mb.mailbox,
                plan=plan,
                tag=st.tag,
            )
            return plan.slot_ids
        return torch.where((ids >= 0) & (ids < self._max_entries), ids, -1).to(torch.int32)

    def delete(self, ids: Sequence[int] | torch.Tensor) -> None:
        """Reclaim specific logical entry IDs from VRAM and `HostStore` (step-boundary operation).

        Accepts a Python `Sequence[int]` (strictly validated against `[0, max_entries)`) or an
        `int32`/`int64` tensor on `self.device` (out-of-range/negative sentinels are ignored,
        matching `put()` and `fetch()`). Safe when loaded (all-VRAM or offloaded) or unloaded
        with preserved `HostStore` entries; empty inputs, duplicates, and absent IDs are no-ops.
        """
        self._require_open("delete")
        norm = _normalize_delete_ids(ids, self._max_entries, self.device)
        if norm is None:
            return

        st = self._state
        if st is not None:
            self._drain_state(st)
            with torch.inference_mode(False):
                if st.directory is not None:
                    st.directory.invalidate_(norm)
                else:
                    assert st.written_mask is not None
                    if isinstance(norm, torch.Tensor):
                        safe = torch.where(
                            (norm >= 0) & (norm < self._max_entries), norm, self._max_entries
                        ).to(torch.int64)
                    else:
                        safe = torch.tensor(norm, dtype=torch.int64, device=self.device)
                    st.written_mask.index_fill_(0, safe, 0)

        if self._state_map.num_entries > 0:
            if isinstance(norm, list):
                self._state_map.delete(norm)
            elif _is_live_tensor(norm):
                valid_ids = [i for i in norm.detach().cpu().tolist() if 0 <= i < self._max_entries]
                if valid_ids:
                    self._state_map.delete(valid_ids)

    def reset(self) -> None:
        """Clear logical session state (drains GPU + worker, resets directory/mask, deletes host entries)."""
        self._require_open("reset")
        st = self._state
        if st is not None:
            self._drain_state(st)
            if st.directory is not None:
                st.directory.reset_()
            elif st.written_mask is not None:
                st.written_mask.zero_()
        self._state_map.clear()

    def _detach_state(self, st: _LoadedState, *, clear_host: bool = False) -> None:
        try:
            if st.mb is not None:
                st.mb.close()
        finally:
            self._state_map.set_pinned_reservation(0)
            self._state = None
            if clear_host:
                self._state_map.clear()

    def unload(self, *, preserve: bool = False) -> None:
        """Free all VRAM and `HostMailbox` resources, optionally preserving occupied entries in `HostStore`.

        When `preserve=False` (default), VRAM, mailbox buffers, and all `HostStore` state entries
        owned by this cache are freed immediately.
        When `preserve=True`, only occupied VRAM entries are streamed into cooled `HostStore`
        entries in bounded batches (~1x peak host RAM), so active weights of another model can
        demote preserved state `pinned -> pageable` without ever dropping live data.
        """
        require_bool(preserve, "preserve")
        if self._closed:
            if preserve:
                self._require_open("unload")
            return
        st = self._state
        if st is None:
            self._state_map.set_pinned_reservation(0)
            if not preserve:
                self._state_map.clear()
            return
        if preserve:
            self._drain_state(st)
            occupied = self._collect_occupied_pairs(st)
            self._save_slots_to_host(st.dev_buf, occupied, cooled=True)
            self._state_map.cool_all()
        elif st.mb is None:
            sync_if_live_cuda(self.device, st.dev_buf)
        self._detach_state(st, clear_host=not preserve)

    def close(self) -> None:
        """Free all VRAM, `HostMailbox`, and `HostStore` entries and mark closed (idempotent).

        If all-VRAM device synchronization fails (for example, during CUDA/HIP Graph capture),
        backing VRAM buffers stay attached and the cache stays open so `close()` can be retried
        once GPU work has quiesced.
        """
        if self._closed:
            return
        self.unload(preserve=False)
        self._closed = True

    def __enter__(self) -> Self:
        self._require_open("__enter__")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.close()
