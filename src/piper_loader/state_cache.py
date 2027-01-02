"""Exclusive read/write fixed-size GPU + owned host RAM runtime state cache."""

from __future__ import annotations

import contextlib
import math
import mmap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import Self

import torch
from piper_kernels.cache import (
    SlotDirectory,
    cache_plan_fetch_,
    cache_plan_put_,
    slot_directory_storage_specs,
)

from . import _core
from ._packing import (
    PackedField,
    align_up,
    build_strided_view,
    compute_allocated_device_bytes,
    require_bool,
    require_int,
    require_nonnegative_int,
    require_positive_int,
    synchronize_if_live_cuda,
    validate_id_tensor,
)
from ._staging import (
    MailboxHandle,
    compute_mailbox_max_entries,
    compute_mailbox_vram_bytes,
    is_current_stream_capturing,
)
from .host_store import GpuRuntime, resolve_default_ram_budgets, resolve_device

_INT32_MAX = (1 << 31) - 1
_SAVE_BATCH_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _PackedLayout:
    """Contiguous 64B-aligned byte layout for fixed-size multi-field entries."""

    fields: tuple[PackedField, ...]
    field_names: frozenset[str]
    entry_bytes: int

    @classmethod
    def from_entry_fields(cls, entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]]) -> Self:
        if not isinstance(entry_fields, Mapping):
            raise TypeError(f"entry_fields must be a Mapping; got {type(entry_fields).__name__}.")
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
            if isinstance(raw_shape, (str, bytes, bytearray, memoryview)) or not isinstance(raw_shape, Sequence):
                raise TypeError(
                    f"Field {name!r} shape must be a Sequence of positive ints; got {type(raw_shape).__name__}."
                )
            if not isinstance(dtype, torch.dtype):
                raise TypeError(f"Field {name!r} dtype must be a torch.dtype; got {dtype!r}.")
            shape = tuple(require_positive_int(dim, f"Field {name!r} dim") for dim in raw_shape)
            field_bytes = math.prod(shape) * dtype.itemsize
            fields.append(PackedField(name, dtype, shape, field_bytes, offset))
            offset = align_up(offset + field_bytes)
        return cls(tuple(fields), frozenset(field.name for field in fields), offset)

    def build_views(self, byte_buffer: torch.Tensor) -> Mapping[str, torch.Tensor]:
        return MappingProxyType({field.name: build_strided_view(byte_buffer, field) for field in self.fields})


def _compute_slot_directory_bytes(num_entries: int, num_resident: int, num_scratch: int, entry_bytes: int) -> int:
    specs = slot_directory_storage_specs(
        num_items=num_entries, num_resident=num_resident, num_scratch=num_scratch, policy="s3_fifo"
    )
    directory_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs.tensors.values())
    mailbox_entries = compute_mailbox_max_entries(num_scratch, entry_bytes=entry_bytes, enable_evict=True)
    plan_bytes = (3 * num_scratch + 1) * 4
    return directory_bytes + compute_mailbox_vram_bytes(mailbox_entries, 1) + plan_bytes


def _is_live_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type != "meta" and type(tensor) is torch.Tensor


def _iter_contiguous_runs(indices: Sequence[int]) -> Iterator[tuple[int, int, int]]:
    """Yield `(start_position, end_position, start_index)` for maximal contiguous index runs."""
    num_indices = len(indices)
    position = 0
    while position < num_indices:
        first_index = indices[position]
        end = position + 1
        while end < num_indices and indices[end] == first_index + (end - position):
            end += 1
        yield position, end, first_index
        position = end


def _normalize_delete_ids(
    ids: Sequence[int] | torch.Tensor, max_entries: int, device: torch.device
) -> torch.Tensor | list[int] | None:
    if isinstance(ids, torch.Tensor):
        validate_id_tensor(ids, device, "ids")
        flat = ids.reshape(-1)
        return None if flat.numel() == 0 else flat
    if isinstance(ids, (str, bytes, bytearray, memoryview)) or not isinstance(ids, Sequence):
        raise TypeError(f"ids must be a Sequence[int] or torch.Tensor; got {type(ids).__name__}.")
    output: list[int] = []
    for index, element in enumerate(ids):
        value = require_int(element, f"ids[{index}]")
        if value < 0 or value >= max_entries:
            raise ValueError(f"ids[{index}]={value} out of range [0, {max_entries}).")
        output.append(value)
    return output or None


def _resolve_global_ids(ids: torch.Tensor, offset: int, count: int, invalid_value: int) -> torch.Tensor:
    valid = (ids >= 0) & (ids < count)
    global_ids = torch.where(valid, ids, 0) + offset if offset else ids
    return torch.where(valid, global_ids, invalid_value)


def _compute_budget_limits(max_entries: int, num_scratch: int, entry_bytes: int) -> tuple[int, int]:
    full = (max_entries + 1) * entry_bytes + max_entries * 4 + (max_entries + 1)
    if num_scratch >= max_entries:
        return full, full
    min_offload = num_scratch * entry_bytes + _compute_slot_directory_bytes(max_entries, 0, num_scratch, entry_bytes)
    return min(min_offload, full), full


def _plan_resident_slots(*, max_entries: int, num_scratch: int, entry_bytes: int, max_vram_bytes: int) -> int:
    low, high, best_resident = 0, max_entries - num_scratch, 0
    while low <= high:
        mid = (low + high) // 2
        needed = (mid + num_scratch) * entry_bytes + _compute_slot_directory_bytes(
            max_entries, mid, num_scratch, entry_bytes
        )
        if needed <= max_vram_bytes:
            best_resident, low = mid, mid + 1
        else:
            high = mid - 1
    return best_resident


def _max_tier_entries(budget_bytes: int | None, entry_bytes: int) -> int | None:
    if budget_bytes is None:
        return None
    return (budget_bytes - (budget_bytes % mmap.PAGESIZE)) // entry_bytes


def _resolve_max_host_entries(
    runtime: GpuRuntime | None,
    max_entries: int,
    entry_bytes: int,
    max_pinned_bytes: int | None,
    max_pageable_bytes: int | None,
) -> int:
    pageable_slots = _max_tier_entries(max_pageable_bytes, entry_bytes)
    if pageable_slots is None:
        return max_entries
    if runtime is None:
        pinned_slots: int | None = 0
    elif max_pinned_bytes is not None:
        pinned_slots = _max_tier_entries(max_pinned_bytes, entry_bytes)
    else:
        default_pinned = resolve_default_ram_budgets()[0]
        pinned_slots = None if default_pinned == 0 else _max_tier_entries(default_pinned, entry_bytes)
    if pinned_slots is None:
        return max_entries
    return min(max_entries, pinned_slots + pageable_slots)


@dataclass(frozen=True)
class StateBuffer:
    """Zero-copy packed GPU staging buffer and per-field views for `StateCache.put()`."""

    buffer: torch.Tensor
    views: Mapping[str, torch.Tensor]


@dataclass(frozen=True)
class _AllVramState:
    device_backing: torch.Tensor  # [max_entries + 1, entry_bytes]; +1 trash row absorbs sentinel writes
    device_buffer: torch.Tensor   # device_backing[:max_entries]
    written_mask: torch.Tensor    # [max_entries + 1] uint8
    views: Mapping[str, torch.Tensor]
    slot_map: torch.Tensor        # [max_entries] int32 identity
    vram_bytes: int


@dataclass(frozen=True)
class _OffloadedState:
    device_buffer: torch.Tensor
    directory: SlotDirectory
    mailbox: MailboxHandle
    plan_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    tag: int
    views: Mapping[str, torch.Tensor]
    vram_bytes: int

    @property
    def slot_map(self) -> torch.Tensor:
        return self.directory.item_to_slot


type _LoadedState = _AllVramState | _OffloadedState


class StateCache:
    """Exclusive read/write fixed-size VRAM + owned host RAM cache for runtime inference state.

    Every live logical entry resides in **either** VRAM **or** this cache's owned host chunks
    (never both), decoupled from :class:`HostStore` weight streaming:

    - All-VRAM mode (`max_vram_bytes=None` or `>= full_vram_bytes`) holds all entries in VRAM
      with 0 bytes of host RAM.
    - Offloaded mode uses `SlotDirectory(policy="s3_fifo")` + `HostMailbox` +
      `cache_exchange_slabs_` so evictions spill into pre-allocated mapped pinned chunks (with
      pageable overflow up to `max_pageable_bytes`) and promoted entries free host slots on
      `done_sequence`.
    - `unload(preserve=True)` streams occupied VRAM entries into pageable chunks (~1x peak RAM)
      and releases pinned chunks; `load()` restores directly to VRAM or promotes back to pinned.
    - `close()` (and `with` exit) frees VRAM, `HostMailbox`, and owned host chunks (idempotent).
    """

    def __init__(
        self,
        entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        max_entries: int,
        max_active: int = 64,
        device: torch.device | str = "cuda",
        runtime: GpuRuntime | None = None,
        max_pinned_bytes: int | None = None,
        max_pageable_bytes: int | None = None,
    ) -> None:
        if runtime is not None and not isinstance(runtime, GpuRuntime):
            raise TypeError(f"runtime must be a GpuRuntime or None; got {type(runtime).__name__}.")
        max_entries = require_positive_int(max_entries, "max_entries")
        if max_entries > _INT32_MAX:
            raise ValueError(f"max_entries must be <= {_INT32_MAX}; got {max_entries}.")
        resolved_pinned = (
            None if max_pinned_bytes is None else require_nonnegative_int(max_pinned_bytes, "max_pinned_bytes")
        )
        resolved_pageable = (
            None if max_pageable_bytes is None else require_nonnegative_int(max_pageable_bytes, "max_pageable_bytes")
        )
        layout = _PackedLayout.from_entry_fields(entry_fields)
        num_scratch = min(require_positive_int(max_active, "max_active"), max_entries)

        self.device = resolve_device(device)
        if runtime is None:
            resolved_runtime = GpuRuntime.create_auto() if self.device.type == "cuda" else None
        else:
            if runtime.backend == "fake" and self.device.type == "cuda":
                raise ValueError(f"StateCache cannot target CUDA/HIP device {self.device} on a fake GpuRuntime.")
            resolved_runtime = runtime
        self.runtime: GpuRuntime | None = resolved_runtime
        self._layout = layout
        self._max_entries = max_entries
        self._max_active = num_scratch
        self._max_host_entries = _resolve_max_host_entries(
            resolved_runtime, max_entries, layout.entry_bytes, resolved_pinned, resolved_pageable
        )
        self._min_vram_bytes, self._full_vram_bytes = _compute_budget_limits(
            max_entries, num_scratch, layout.entry_bytes
        )
        self._state_map = _core.HostStateMap(
            None if resolved_runtime is None else resolved_runtime._raw,
            max_entries, layout.entry_bytes, resolved_pinned, resolved_pageable,
        )
        self._state: _LoadedState | None = None
        self._closed = False

    @staticmethod
    def compute_entry_bytes(entry_fields: Mapping[str, tuple[tuple[int, ...], torch.dtype]]) -> int:
        """Return exact 64B-aligned packed bytes per entry for `entry_fields`."""
        return _PackedLayout.from_entry_fields(entry_fields).entry_bytes

    def _compute_batch_entries(self) -> int:
        return max(1, _SAVE_BATCH_BYTES // self._layout.entry_bytes)

    def _drain_state(self, state: _LoadedState) -> None:
        if isinstance(state, _OffloadedState):
            state.mailbox.drain()
        else:
            synchronize_if_live_cuda(self.device, state.device_buffer)

    def _validate_host_save_capacity(self, entry_ids: Sequence[int]) -> None:
        existing = frozenset(self._state_map.live_ids()) if self._state_map.num_entries else frozenset()
        new_count = len({entry_id for entry_id in entry_ids if entry_id not in existing})
        if self._state_map.num_entries + new_count > self._max_host_entries:
            raise RuntimeError(
                f"StateCache host RAM capacity exhausted for {new_count} new entries of "
                f"{self._layout.entry_bytes}B (max_host_entries={self._max_host_entries})."
            )

    def _save_slots_to_host(
        self, device_buffer: torch.Tensor, slot_entry_pairs: Sequence[tuple[int, int]], *, pageable: bool
    ) -> None:
        """Stream `(physical_slot, logical_entry_id)` entries from `device_buffer` into host chunks."""
        if not slot_entry_pairs or not _is_live_tensor(device_buffer):
            return
        self._validate_host_save_capacity([entry_id for _, entry_id in slot_entry_pairs])
        stride_bytes = self._layout.entry_bytes
        batch_size = min(len(slot_entry_pairs), self._compute_batch_entries())
        newly_inserted: list[int] = []
        try:
            with torch.inference_mode(False):
                stage_cpu = torch.empty((batch_size, stride_bytes), dtype=torch.uint8, device="cpu")
                for start in range(0, len(slot_entry_pairs), batch_size):
                    batch = slot_entry_pairs[start : start + batch_size]
                    slots = [slot for slot, _ in batch]
                    entry_ids = [entry_id for _, entry_id in batch]
                    # Copy contiguous physical-slot runs with zero extra GPU allocations.
                    for position, end, first_slot in _iter_contiguous_runs(slots):
                        stage_cpu[position:end].copy_(
                            device_buffer[first_slot : first_slot + (end - position)], non_blocking=False
                        )
                    newly_inserted.extend(
                        self._state_map.put_batch_pointer(
                            entry_ids, int(stage_cpu.data_ptr()), len(batch) * stride_bytes, pageable=pageable
                        )
                    )
        except BaseException:
            if newly_inserted:
                with contextlib.suppress(BaseException):
                    self._state_map.delete(newly_inserted)
            raise

    def _restore_host_into_all_vram(self, device_buffer: torch.Tensor, written_mask: torch.Tensor) -> None:
        """Stream all preserved host entries into `device_buffer`, clearing host state only on success."""
        if not _is_live_tensor(device_buffer):
            return
        live_ids = self._state_map.live_ids()
        if not live_ids:
            return
        stride_bytes = self._layout.entry_bytes
        batch_size = min(len(live_ids), self._compute_batch_entries())
        with torch.inference_mode(False):
            stage_cpu = torch.empty((batch_size, stride_bytes), dtype=torch.uint8, device="cpu")
            for start in range(0, len(live_ids), batch_size):
                entry_ids = live_ids[start : start + batch_size]
                self._state_map.read_batch_pointer(entry_ids, int(stage_cpu.data_ptr()), len(entry_ids) * stride_bytes)
                # Copy contiguous logical-ID runs with zero extra GPU allocations.
                for position, end, first_id in _iter_contiguous_runs(entry_ids):
                    device_buffer[first_id : first_id + (end - position)].copy_(
                        stage_cpu[position:end], non_blocking=False
                    )
                    written_mask[first_id : first_id + (end - position)].fill_(1)
        self._state_map.clear()

    def _clear_host_state(self) -> None:
        self._state_map.reserve_pinned(0)
        self._state_map.clear()

    def _collect_occupied_pairs(self, state: _LoadedState) -> list[tuple[int, int]]:
        if not _is_live_tensor(state.device_buffer):
            return []
        if isinstance(state, _OffloadedState):
            slot_to_entry = state.directory.slot_to_item.detach().cpu().tolist()
            return [(slot, int(entry_id)) for slot, entry_id in enumerate(slot_to_entry) if int(entry_id) >= 0]
        mask = state.written_mask[: self._max_entries].detach().cpu().tolist()
        return [(index, index) for index, flag in enumerate(mask) if flag]

    def _load_all_vram(self) -> _AllVramState:
        stride_bytes = self._layout.entry_bytes
        with torch.inference_mode(False):
            backing = torch.empty((self._max_entries + 1, stride_bytes), dtype=torch.uint8, device=self.device)
            device_buffer = backing[: self._max_entries]
            written_mask = torch.zeros((self._max_entries + 1,), dtype=torch.uint8, device=self.device)
            slot_map = torch.arange(self._max_entries, dtype=torch.int32, device=self.device)
            views = self._layout.build_views(device_buffer)
            self._restore_host_into_all_vram(device_buffer, written_mask)
        self._state_map.reserve_pinned(0)
        return _AllVramState(
            device_backing=backing,
            device_buffer=device_buffer,
            written_mask=written_mask,
            views=views,
            slot_map=slot_map,
            vram_bytes=compute_allocated_device_bytes((backing, slot_map, written_mask)),
        )

    def _load_offloaded(self, num_resident: int) -> _OffloadedState:
        stride_bytes = self._layout.entry_bytes
        with torch.inference_mode(False):
            device_buffer = torch.empty(
                (num_resident + self._max_active, stride_bytes), dtype=torch.uint8, device=self.device
            )
            directory = SlotDirectory.empty(
                num_items=self._max_entries,
                num_resident=num_resident,
                num_scratch=self._max_active,
                policy="s3_fifo",
                device=self.device,
            )
            plan_buffers = (
                torch.empty((self._max_active,), dtype=torch.int32, device=self.device),
                torch.empty((self._max_active,), dtype=torch.int32, device=self.device),
                torch.empty((self._max_active,), dtype=torch.int32, device=self.device),
                torch.zeros((1,), dtype=torch.int32, device=self.device),
            )
            views = self._layout.build_views(device_buffer)
        mailbox = MailboxHandle(
            self.runtime,
            self.device,
            max_entries=self._max_active,
            max_slabs=1,
            max_slab_bytes=(stride_bytes,),
            enable_evict=True,
        )
        tag = 0
        try:
            if mailbox.stager is not None:
                tag = mailbox.stager.register_exclusive_state(
                    self._state_map,
                    (device_buffer, *directory.directory_tensors(), *plan_buffers, self._state_map),
                )
            if _is_live_tensor(device_buffer):
                pinned_target = max(
                    self._state_map.num_entries, self._max_entries - max(0, num_resident - self._max_active)
                )
                self._state_map.reserve_pinned(pinned_target)
                synchronize_if_live_cuda(self.device, device_buffer)
        except BaseException:
            with contextlib.suppress(BaseException):
                self._state_map.release_pinned()
            with contextlib.suppress(BaseException):
                mailbox.close()
            raise
        vram_bytes = (
            compute_allocated_device_bytes((device_buffer, *directory.directory_tensors(), *plan_buffers))
            + mailbox.vram_bytes
        )
        return _OffloadedState(
            device_buffer=device_buffer,
            directory=directory,
            mailbox=mailbox,
            plan_buffers=plan_buffers,
            tag=tag,
            views=views,
            vram_bytes=vram_bytes,
        )

    def load(self, *, max_vram_bytes: int | None = None) -> Self:
        """Allocate VRAM (and `HostMailbox` if offloaded), restoring any preserved host entries."""
        self._require_open("load")
        self._require_not_capturing("load")
        budget = None if max_vram_bytes is None else require_nonnegative_int(max_vram_bytes, "max_vram_bytes")
        num_resident: int | None = None
        if budget is not None and budget < self._full_vram_bytes:
            if budget < self._min_vram_bytes:
                raise ValueError(
                    f"max_vram_bytes ({budget}) is below minimum required ({self._min_vram_bytes}) for "
                    f"max_active={self._max_active} scratch slots and directory metadata."
                )
            if self.device.type not in ("cuda", "meta"):
                raise ValueError(f"Offloaded StateCache requires a CUDA/ROCm GPU or meta device; got {self.device}.")
            num_resident = _plan_resident_slots(
                max_entries=self._max_entries,
                num_scratch=self._max_active,
                entry_bytes=self._layout.entry_bytes,
                max_vram_bytes=budget,
            )

        state = self._state
        if state is None:
            self._state = self._load_all_vram() if num_resident is None else self._load_offloaded(num_resident)
            return self

        same_mode = isinstance(state, _AllVramState) if num_resident is None else isinstance(state, _OffloadedState)
        target_slots = self._max_entries if num_resident is None else num_resident + self._max_active
        if same_mode and int(state.device_buffer.shape[0]) == target_slots:
            return self

        # Live resize: drain GPU + worker post-done cleanup, save only occupied VRAM slots into
        # host chunks, close old mailbox & release old VRAM before allocating new VRAM (~1x RAM/VRAM).
        self._drain_state(state)
        occupied = self._collect_occupied_pairs(state)
        self._save_slots_to_host(state.device_buffer, occupied, pageable=num_resident is None)
        self._detach_state(state, release_pinned=False)
        del state

        # On VRAM OOM during new allocation, live entries stay safely preserved in host RAM and
        # unused pinned chunks are released cleanly!
        try:
            self._state = self._load_all_vram() if num_resident is None else self._load_offloaded(num_resident)
        except BaseException:
            with contextlib.suppress(BaseException):
                self._state_map.release_pinned()
            raise
        return self

    def _require_open(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"StateCache is closed; cannot call {operation}().")

    def _require_not_capturing(self, operation: str) -> None:
        if is_current_stream_capturing(self.runtime, self.device):
            raise RuntimeError(f"Cannot call StateCache.{operation}() during CUDA/HIP Graph capture.")

    def _require_loaded(self, operation: str) -> _LoadedState:
        self._require_open(operation)
        if self._state is None:
            raise RuntimeError(f"StateCache is not loaded; call load() before {operation}().")
        return self._state

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_loaded(self) -> bool:
        return self._state is not None

    @property
    def is_offloaded(self) -> bool:
        return isinstance(self._state, _OffloadedState)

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
        """Exact logical host bytes currently held in owned host chunks for this `StateCache`."""
        return self._state_map.ram_bytes

    @property
    def pinned_ram_bytes(self) -> int:
        """Allocated GPU-pinned host chunk bytes currently held by this `StateCache`."""
        return self._state_map.pinned_ram_bytes

    @property
    def pageable_ram_bytes(self) -> int:
        """Allocated OS pageable host chunk bytes currently held by this `StateCache`."""
        return self._state_map.pageable_ram_bytes

    @property
    def num_vram_slots(self) -> int:
        return int(self._require_loaded("num_vram_slots").device_buffer.shape[0])

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        """Immutable zero-copy per-field GPU views indexed by physical slot."""
        state = self._require_loaded("views")
        if torch.compiler.is_compiling():
            buffer = (
                state.device_backing[: self._max_entries]
                if isinstance(state, _AllVramState)
                else state.device_buffer
            )
            return self._layout.build_views(buffer)
        return state.views

    @property
    def slot_map(self) -> torch.Tensor:
        """`[max_entries]` int32 GPU tensor mapping logical entry ID -> physical slot (`-1` if absent)."""
        return self._require_loaded("slot_map").slot_map

    def allocate_buffer(self, num_entries: int = 1) -> StateBuffer:
        """Allocate a packed GPU staging buffer matching this cache's layout for zero-copy `put()`."""
        self._require_loaded("allocate_buffer")
        num_allocated = require_positive_int(num_entries, "num_entries")
        with torch.inference_mode(False):
            buffer = torch.empty((num_allocated, self._layout.entry_bytes), dtype=torch.uint8, device=self.device)
            return StateBuffer(buffer=buffer, views=self._layout.build_views(buffer))

    def _resolve_source_buffer(
        self, sources: StateBuffer | Mapping[str, torch.Tensor], num_entries: int
    ) -> torch.Tensor:
        expected = (num_entries, self._layout.entry_bytes)
        if isinstance(sources, StateBuffer):
            buffer = sources.buffer
            if (
                not isinstance(buffer, torch.Tensor)
                or buffer.device != self.device
                or buffer.dtype is not torch.uint8
                or tuple(buffer.shape) != expected
            ):
                raise ValueError(f"StateBuffer.buffer must be uint8 {expected} on {self.device}.")
            return buffer
        if not isinstance(sources, Mapping):
            raise TypeError(
                f"sources must be a StateBuffer or Mapping[str, torch.Tensor]; got {type(sources).__name__}."
            )
        if sources.keys() != self._layout.field_names:
            raise ValueError(f"sources keys {sorted(sources)} != cache fields {sorted(self._layout.field_names)}.")
        buffer = torch.empty(expected, dtype=torch.uint8, device=self.device)
        destination_views = self._layout.build_views(buffer)
        for field in self._layout.fields:
            source = sources[field.name]
            if not isinstance(source, torch.Tensor):
                raise TypeError(f"source field {field.name!r} must be a torch.Tensor; got {type(source).__name__}.")
            if (
                source.device != self.device
                or source.dtype is not field.dtype
                or tuple(source.shape) != (num_entries, *field.shape)
            ):
                raise ValueError(
                    f"source field {field.name!r} must be {field.dtype} {(num_entries, *field.shape)} on {self.device}."
                )
            destination_views[field.name].copy_(source)
        return buffer

    def _resolve_entry_range(self, entry_offset: int, num_entries: int | None) -> tuple[int, int]:
        offset = require_nonnegative_int(entry_offset, "entry_offset")
        if offset > self._max_entries:
            raise ValueError(f"entry_offset ({offset}) exceeds max_entries ({self._max_entries}).")
        count = (
            self._max_entries - offset if num_entries is None else require_nonnegative_int(num_entries, "num_entries")
        )
        if offset + count > self._max_entries:
            raise ValueError(
                f"entry_offset + num_entries ({offset + count}) exceeds max_entries ({self._max_entries})."
            )
        return offset, count

    def put(
        self,
        ids: torch.Tensor,
        sources: StateBuffer | Mapping[str, torch.Tensor],
        *,
        admit: bool = True,
        entry_offset: int = 0,
        num_entries: int | None = None,
    ) -> None:
        """Write finalized entries (exclusive S3-FIFO + `HostMailbox` if offloaded, scatter if all-VRAM).

        Logical IDs are expected to be freshly allocated or reclaimed via `delete()` (or
        `reset()`); overwriting an already-evicted host-resident ID with `admit=True` without
        calling `delete()` first preserves correctness but retains its prior host entry until
        re-evicted, `delete()`, `unload()`, or `reset()`. When `entry_offset` / `num_entries` are
        given, `ids` are local indices in `[0, num_entries)` mapped onto `[entry_offset, ...)`.
        """
        state = self._require_loaded("put")
        require_bool(admit, "admit")
        offset, count = self._resolve_entry_range(entry_offset, num_entries)
        validate_id_tensor(ids, self.device, "ids")
        num_put = int(ids.numel())
        source_buffer = self._resolve_source_buffer(sources, num_put)
        if isinstance(state, _OffloadedState):
            if not torch.compiler.is_compiling():
                state.mailbox.validate_status()
            if num_put == 0:
                return
            put_cap = min(num_put, count)
            reuse_plan = put_cap <= self._max_active
            out_src, out_slots, out_evict, out_num = state.plan_buffers
            plan = cache_plan_put_(
                ids,
                state.directory,
                item_offset=offset,
                item_count=count,
                admit=admit,
                out_src_indices=out_src if reuse_plan else None,
                out_dst_slots=out_slots if reuse_plan else None,
                out_evict_items=out_evict if reuse_plan else None,
                out_num_ops=out_num,
            )
            if put_cap > 0:
                state.mailbox.stage_slabs(
                    (state.device_buffer,),
                    plan,
                    put_sources=(source_buffer,),
                    slice_range=(0, put_cap),
                    tag=state.tag,
                    validate_status=False,
                )
            return
        if num_put == 0:
            return
        safe = _resolve_global_ids(ids.reshape(-1), offset, count, self._max_entries).to(torch.int64)
        state.device_backing.index_copy_(0, safe, source_buffer)
        state.written_mask.index_fill_(0, safe, 1)

    def fetch(self, ids: torch.Tensor, *, entry_offset: int = 0, num_entries: int | None = None) -> torch.Tensor:
        """Ensure needed entries (`<= max_active`) reside in VRAM and return GPU `int32` slot IDs.

        When `entry_offset` / `num_entries` are specified, `ids` are local indices in
        `[0, num_entries)` mapped to global entries `[entry_offset, entry_offset + num_entries)`.
        At most `max_active` unique misses are fetched per call; excess misses map to `-1`.
        """
        state = self._require_loaded("fetch")
        offset, count = self._resolve_entry_range(entry_offset, num_entries)
        validate_id_tensor(ids, self.device, "ids")
        if isinstance(state, _OffloadedState):
            if not torch.compiler.is_compiling():
                state.mailbox.validate_status()
            out_fetch, out_slots, out_evict, out_num = state.plan_buffers
            plan = cache_plan_fetch_(
                ids,
                state.directory,
                item_offset=offset,
                item_count=count,
                max_ops=self._max_active,
                record_evictions=True,
                out_fetch_items=out_fetch,
                out_dst_slots=out_slots,
                out_evict_items=out_evict,
                out_num_ops=out_num,
            )
            assert plan.slot_ids is not None
            num_requested = ids.numel()
            fetch_cap = min(count, self._max_active)
            if isinstance(num_requested, int):
                fetch_cap = min(num_requested, fetch_cap)
            if fetch_cap > 0:
                state.mailbox.stage_slabs(
                    (state.device_buffer,),
                    plan,
                    slice_range=(0, fetch_cap),
                    tag=state.tag,
                    validate_status=False,
                )
            return plan.slot_ids
        return _resolve_global_ids(ids, offset, count, -1).to(torch.int32)

    def delete(self, ids: Sequence[int] | torch.Tensor) -> None:
        """Reclaim specific logical entry IDs from VRAM and host chunks (step-boundary operation).

        Accepts a Python `Sequence[int]` (`[0, max_entries)`) or an `int32`/`int64` tensor on
        `self.device` (out-of-range/negative sentinels ignored). Safe when loaded or unloaded
        with preserved host entries; empty inputs, duplicates, and absent IDs are no-ops.
        """
        self._require_open("delete")
        self._require_not_capturing("delete")
        normalized = _normalize_delete_ids(ids, self._max_entries, self.device)
        if normalized is None:
            return

        state = self._state
        if state is not None:
            self._drain_state(state)
            with torch.inference_mode(False):
                if isinstance(state, _OffloadedState):
                    state.directory.invalidate_(normalized)
                else:
                    safe = (
                        _resolve_global_ids(normalized, 0, self._max_entries, self._max_entries).to(torch.int64)
                        if isinstance(normalized, torch.Tensor)
                        else torch.tensor(normalized, dtype=torch.int64, device=self.device)
                    )
                    state.written_mask.index_fill_(0, safe, 0)

        if self._state_map.num_entries > 0:
            if isinstance(normalized, list):
                self._state_map.delete(normalized)
            elif _is_live_tensor(normalized):
                valid_ids = [
                    entry_id for entry_id in normalized.detach().cpu().tolist() if 0 <= entry_id < self._max_entries
                ]
                if valid_ids:
                    self._state_map.delete(valid_ids)

    def reset(self) -> None:
        """Clear logical session state (drains GPU + worker, resets directory/mask, deletes host entries)."""
        self._require_open("reset")
        self._require_not_capturing("reset")
        state = self._state
        if state is not None:
            self._drain_state(state)
            if isinstance(state, _OffloadedState):
                state.directory.reset_()
            else:
                state.written_mask.zero_()
        self._state_map.clear()

    def _detach_state(self, state: _LoadedState, *, clear_host: bool = False, release_pinned: bool = True) -> None:
        try:
            if isinstance(state, _OffloadedState):
                state.mailbox.close()
        finally:
            self._state = None
            if clear_host:
                self._clear_host_state()
            elif release_pinned:
                self._state_map.release_pinned()

    def unload(self, *, preserve: bool = False) -> None:
        """Free VRAM and `HostMailbox`, optionally preserving occupied entries in pageable host RAM."""
        require_bool(preserve, "preserve")
        if self._closed:
            if preserve:
                self._require_open("unload")
            return
        self._require_not_capturing("unload")
        state = self._state
        if state is None:
            if preserve:
                self._state_map.release_pinned()
            else:
                self._clear_host_state()
            return
        if preserve:
            self._drain_state(state)
            self._save_slots_to_host(state.device_buffer, self._collect_occupied_pairs(state), pageable=True)
        elif isinstance(state, _AllVramState):
            synchronize_if_live_cuda(self.device, state.device_buffer)
        self._detach_state(state, clear_host=not preserve, release_pinned=preserve)

    def close(self) -> None:
        """Free all VRAM, `HostMailbox`, and owned host chunks and mark closed (idempotent)."""
        if self._closed:
            return
        self._require_not_capturing("close")
        self.unload(preserve=False)
        self._closed = True

    def __enter__(self) -> Self:
        self._require_open("__enter__")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.close()
