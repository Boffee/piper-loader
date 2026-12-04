"""1-DMA packed MoE `ExpertPool`: full-VRAM CUDA/HIP Graphs + 50/50 miss-list & wave streaming."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from . import _core
from .checkpoint import WeightSource
from .host_store import (
    HostStore,
    TicketRing,
    current_stream_handle,
    resolve_device,
    resolve_ticket_ring,
)

_FIELD_ALIGN = 64


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One field inside a 1-DMA packed expert record."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    variable_bytes: bool
    nbytes: int
    record_offset: int


class SlotSchema:
    """Contiguous 1-DMA packed record layout for an :class:`ExpertPool`.

    Accepts either `(torch.dtype, shape)` for fixed native-dtype tensors or an
    `int` `max_bytes` for variable-size `uint8` packed byte drawers. All fields
    are laid out at 64-byte-aligned offsets inside a single `record_stride` byte
    record so every expert miss stages in **1 single GPU DMA**.
    """

    def __init__(self, fields: Mapping[str, int | tuple[torch.dtype, Sequence[int]]]) -> None:
        if not fields:
            raise ValueError("SlotSchema requires at least one field.")
        specs: list[FieldSpec] = []
        offset = 0
        for name, desc in fields.items():
            if isinstance(desc, int):
                if isinstance(desc, bool) or desc <= 0:
                    raise ValueError(f"Field {name!r} max_bytes must be a positive int.")
                nbytes = desc
                spec = FieldSpec(
                    name=name,
                    dtype=torch.uint8,
                    shape=(desc,),
                    variable_bytes=True,
                    nbytes=nbytes,
                    record_offset=offset,
                )
            else:
                dtype, raw_shape = desc
                shape = tuple(int(d) for d in raw_shape)
                elems = 1
                for d in shape:
                    if d <= 0:
                        raise ValueError(f"Field {name!r} shape dims must be > 0; got {shape}.")
                    elems *= d
                elem_size = int(torch.empty(0, dtype=dtype).element_size())
                nbytes = elems * elem_size
                spec = FieldSpec(
                    name=name,
                    dtype=dtype,
                    shape=shape,
                    variable_bytes=False,
                    nbytes=nbytes,
                    record_offset=offset,
                )
            specs.append(spec)
            offset = _align_up(offset + nbytes, _FIELD_ALIGN)

        self.fields: tuple[FieldSpec, ...] = tuple(specs)
        self.field_by_name: Mapping[str, FieldSpec] = MappingProxyType({f.name: f for f in specs})
        self.record_stride: int = max(_FIELD_ALIGN, offset)


def _make_strided_views(slab_u8: torch.Tensor, schema: SlotSchema) -> MappingProxyType[str, torch.Tensor]:
    """Build zero-copy native-dtype `[slots, *field_shape]` strided views over `slab_u8`."""
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    flat = slab_u8.reshape(-1)
    views: dict[str, torch.Tensor] = {}
    for f in schema.fields:
        elem_bytes = int(torch.empty(0, dtype=f.dtype).element_size())
        if f.record_offset % elem_bytes != 0 or stride_bytes % elem_bytes != 0:
            raise ValueError(
                f"Field {f.name!r} alignment incompatible with dtype {f.dtype} ({elem_bytes}B)."
            )
        typed_flat = flat.view(f.dtype)
        start_elem = f.record_offset // elem_bytes
        slot_stride_elem = stride_bytes // elem_bytes
        inner_strides: list[int] = [1] * len(f.shape)
        acc = 1
        for i in range(len(f.shape) - 1, -1, -1):
            inner_strides[i] = acc
            acc *= f.shape[i]
        views[f.name] = torch.as_strided(
            typed_flat,
            size=(num_slots, *f.shape),
            stride=(slot_stride_elem, *inner_strides),
            storage_offset=start_elem,
        )
    return MappingProxyType(views)


@dataclass(frozen=True, slots=True)
class ResidentExpertViews:
    """Stable full-VRAM slab views & `expert_to_slot` maps (0 per-layer calls, CUDA/HIP Graph safe)."""

    views: Mapping[str, torch.Tensor]
    expert_to_slot: Mapping[Hashable, torch.Tensor]
    slab: torch.Tensor
    record_stride: int


@dataclass(frozen=True, slots=True)
class ExpertWave:
    """One ready wave of resident or staged experts."""

    index: int
    group_id: Hashable
    expert_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    expert_to_slot: torch.Tensor
    views: Mapping[str, torch.Tensor]
    is_hit_wave: bool
    in_scratch: bool


class ExpertPool:
    """Rust-backed 1-DMA packed MoE expert slab cache and zero-overhead resident store."""

    def __init__(
        self,
        host: HostStore,
        schema: SlotSchema,
        max_slots: int,
        *,
        device: torch.device | str = "cuda",
        scratch_slots: int = 0,
        policy: str = "s3_fifo",
        tickets: TicketRing | None = None,
    ) -> None:
        if max_slots <= 0:
            raise ValueError("max_slots must be > 0.")
        if scratch_slots < 0:
            raise ValueError("scratch_slots must be >= 0.")
        self.host = host
        self.schema = schema
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        self._copy_stream_obj: Any = (
            torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        )
        with torch.inference_mode(False):
            self._slab = torch.empty(
                (max_slots, schema.record_stride), dtype=torch.uint8, device=self.device
            )
            self._scratch: torch.Tensor | None = (
                torch.empty(
                    (scratch_slots, schema.record_stride), dtype=torch.uint8, device=self.device
                )
                if scratch_slots > 0
                else None
            )
        self._views = _make_strided_views(self._slab, schema)
        self._scratch_views = (
            None if self._scratch is None else _make_strided_views(self._scratch, schema)
        )
        self._raw = _core.ExpertPool(
            host._raw,
            self.tickets._raw,
            schema.record_stride,
            int(self._slab.data_ptr()),
            max_slots,
            0 if self._scratch is None else int(self._scratch.data_ptr()),
            scratch_slots,
            policy,
        )
        self._group_id_to_int: dict[Hashable, int] = {}
        self._group_num_experts: dict[int, int] = {}
        self._gpu_slot_maps: dict[Hashable, torch.Tensor] = {}

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        return self._views

    @property
    def scratch_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._scratch_views

    @property
    def slab(self) -> torch.Tensor:
        return self._slab

    @property
    def record_stride(self) -> int:
        return self.schema.record_stride

    @property
    def gpu_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_experts]` tables updated automatically on every bind/evict."""
        return MappingProxyType(self._gpu_slot_maps)

    def _copy_stream_handle(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def register_group(
        self,
        group_id: Hashable,
        experts: Sequence[Mapping[str, WeightSource]],
    ) -> None:
        """Register one MoE layer's experts as 1-DMA packed records in `HostStore`."""
        if group_id in self._group_id_to_int:
            raise ValueError(f"Expert group {group_id!r} already registered.")
        if not experts:
            raise ValueError("experts must be non-empty.")

        gid = len(self._group_id_to_int)
        weight_ids: list[int] = []
        for idx, expert_map in enumerate(experts):
            fields: list[tuple[int, WeightSource]] = []
            for spec in self.schema.fields:
                if spec.name not in expert_map:
                    raise ValueError(f"Expert {idx} missing schema field {spec.name!r}.")
                src = expert_map[spec.name]
                nbytes = src.nbytes
                if spec.variable_bytes:
                    if nbytes == 0 or nbytes > spec.nbytes:
                        raise ValueError(
                            f"Expert {idx} field {spec.name!r} nbytes={nbytes} outside [1, {spec.nbytes}]."
                        )
                elif nbytes != spec.nbytes:
                    raise ValueError(
                        f"Expert {idx} field {spec.name!r} nbytes={nbytes} != {spec.nbytes}."
                    )
                fields.append((spec.record_offset, src))
            weight_ids.append(self.host.register_packed_record(self.schema.record_stride, fields))

        with torch.inference_mode(False):
            gpu_map = torch.full((len(experts),), -1, dtype=torch.int32, device=self.device)
        self._raw.register_group(gid, weight_ids, int(gpu_map.data_ptr()))
        self._group_id_to_int[group_id] = gid
        self._group_num_experts[gid] = len(experts)
        self._gpu_slot_maps[group_id] = gpu_map

    def _resolve_gids(self, groups: Iterable[Hashable] | None) -> tuple[list[Hashable], list[int]]:
        names = list(self._group_id_to_int.keys()) if groups is None else list(dict.fromkeys(groups))
        gids = [self._group_id_to_int[g] for g in names]
        return names, gids

    def is_resident(self, groups: Iterable[Hashable] | None = None) -> bool:
        _, gids = self._resolve_gids(groups)
        return self._raw.is_all_resident(gids)

    @contextlib.contextmanager
    def resident_views(
        self,
        groups: Iterable[Hashable] | None = None,
        *,
        cache_in_ram: bool = False,
    ) -> Iterator[ResidentExpertViews]:
        """Borrow full-VRAM stable slab views & `expert_to_slot` maps (0 per-layer calls)."""
        names, gids = self._resolve_gids(groups)
        copy_s = self._copy_stream_handle()
        comp_s = self._compute_stream_handle()
        self._raw.begin_resident_session(gids, copy_s, cache_in_ram)
        try:
            yield ResidentExpertViews(
                views=self._views,
                expert_to_slot=MappingProxyType({g: self._gpu_slot_maps[g] for g in names}),
                slab=self._slab,
                record_stride=self.schema.record_stride,
            )
        finally:
            self._raw.end_resident_session(comp_s)

    def stage_misses(
        self,
        group_id: Hashable,
        miss_expert_ids: Sequence[int] | torch.Tensor,
        *,
        bypass: bool = False,
        record_stats: bool | None = None,
    ) -> tuple[list[tuple[int, int]], bool, list[int]]:
        """Zero-stall GPU miss-list entry point: stage missed experts and update live GPU slot map.

        Returns `(staged_pairs, in_scratch, remaining_misses)`. Caller must call
        `release_wave([sid for _, sid in staged_pairs], in_scratch=in_scratch)`
        after enqueuing the miss kernel on the compute stream.
        """
        gid = self._group_id_to_int[group_id]
        ids = _normalize_expert_ids(miss_expert_ids)
        eff_stats = (not bypass) if record_stats is None else record_stats
        pairs, in_scratch, _fast, remaining = self._raw.stage_misses(
            gid, ids, self._copy_stream_handle(), self._compute_stream_handle(), bypass, eff_stats
        )
        return pairs, in_scratch, remaining

    def release_wave(self, slot_ids: Sequence[int], *, in_scratch: bool = False) -> int:
        """Stamp one shared deli-ticket releasing `slot_ids` after compute enqueue."""
        return self._raw.release_wave(list(slot_ids), in_scratch, self._compute_stream_handle())

    @contextlib.contextmanager
    def waves(
        self,
        group_id: Hashable,
        expert_ids: Sequence[int] | torch.Tensor,
        *,
        bypass: bool = False,
        record_stats: bool | None = None,
    ) -> Iterator[Iterator[ExpertWave]]:
        """Hit-first wave iterator (simple fallback & prefill `bypass=True` streaming)."""
        gid = self._group_id_to_int[group_id]
        eff_stats = (not bypass) if record_stats is None else record_stats
        comp_s = self._compute_stream_handle()
        copy_s = self._copy_stream_handle()

        def _gen() -> Generator[ExpertWave]:
            ids = _normalize_expert_ids(expert_ids)
            if not ids:
                return
            hit_pairs, _in_sc, fast_path, remaining = self._raw.acquire_hits(
                gid, ids, comp_s, eff_stats
            )
            wave_idx = 0
            if fast_path:
                num_e = self._group_num_experts[gid]
                yield ExpertWave(
                    index=0,
                    group_id=group_id,
                    expert_ids=tuple(range(num_e)),
                    slot_ids=(),
                    expert_to_slot=self._gpu_slot_maps[group_id],
                    views=self._views,
                    is_hit_wave=True,
                    in_scratch=False,
                )
                return

            if hit_pairs:
                hit_sids = tuple(s for _, s in hit_pairs)
                try:
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in hit_pairs),
                        slot_ids=hit_sids,
                        expert_to_slot=self._build_wave_map(gid, hit_pairs),
                        views=self._views,
                        is_hit_wave=True,
                        in_scratch=False,
                    )
                finally:
                    self._raw.release_wave(list(hit_sids), False, comp_s)
                wave_idx += 1

            while remaining:
                pairs, in_scratch, _fp, remaining = self._raw.stage_misses(
                    gid, remaining, copy_s, comp_s, bypass, eff_stats
                )
                if not pairs:
                    raise RuntimeError(f"No available expert slots for group {group_id!r} misses {remaining}.")
                sids = tuple(s for _, s in pairs)
                views = self._scratch_views if in_scratch else self._views
                assert views is not None
                try:
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in pairs),
                        slot_ids=sids,
                        expert_to_slot=self._build_wave_map(gid, pairs),
                        views=views,
                        is_hit_wave=False,
                        in_scratch=in_scratch,
                    )
                finally:
                    self._raw.release_wave(list(sids), in_scratch, comp_s)
                wave_idx += 1

        gen = _gen()
        try:
            yield gen
        finally:
            gen.close()

    def _build_wave_map(self, gid: int, pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
        num_e = self._group_num_experts[gid]
        mapping = [-1] * num_e
        for eid, sid in pairs:
            mapping[eid] = sid
        return torch.tensor(mapping, dtype=torch.int32, device=self.device)

    def prefetch(self, group_id: Hashable, expert_ids: Sequence[int] | torch.Tensor) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.prefetch(gid, _normalize_expert_ids(expert_ids), self._copy_stream_handle())

    def pin(self, group_id: Hashable, expert_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.pin_experts(gid, [int(e) for e in expert_ids])

    def unpin(self, group_id: Hashable, expert_ids: Sequence[int]) -> int:
        gid = self._group_id_to_int[group_id]
        return self._raw.unpin_experts(gid, [int(e) for e in expert_ids])

    def resize(self, new_max_slots: int, *, new_scratch_slots: int | None = None) -> None:
        """Step-boundary dynamic resize preserving the hottest resident experts via D2D copy."""
        if new_max_slots <= 0:
            raise ValueError("new_max_slots must be > 0.")
        eff_scratch = (
            (0 if self._scratch is None else int(self._scratch.shape[0]))
            if new_scratch_slots is None
            else new_scratch_slots
        )
        with torch.inference_mode(False):
            new_slab = torch.empty(
                (new_max_slots, self.schema.record_stride), dtype=torch.uint8, device=self.device
            )
            new_scratch = (
                torch.empty(
                    (eff_scratch, self.schema.record_stride), dtype=torch.uint8, device=self.device
                )
                if eff_scratch > 0
                else None
            )
        self._raw.resize(
            int(new_slab.data_ptr()),
            new_max_slots,
            0 if new_scratch is None else int(new_scratch.data_ptr()),
            eff_scratch,
            self._copy_stream_handle(),
        )
        self._slab = new_slab
        self._scratch = new_scratch
        self._views = _make_strided_views(new_slab, self.schema)
        self._scratch_views = (
            None if new_scratch is None else _make_strided_views(new_scratch, self.schema)
        )

    def stats(self) -> dict[str, Any]:
        return self._raw.stats()


def _normalize_expert_ids(expert_ids: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(expert_ids, torch.Tensor):
        if expert_ids.numel() == 0:
            return []
        raw = expert_ids.detach().reshape(-1).to("cpu").tolist()
        return [int(x) for x in raw if int(x) >= 0]
    return [int(x) for x in expert_ids if int(x) >= 0]
