"""1-DMA packed MoE `ExpertPool`: full-VRAM CUDA/HIP Graphs + 50/50 miss-list & wave streaming."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from piper_kernels.ops import MoEActivation, MoEWeights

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
_GATED_MOE_ACTIVATIONS: frozenset[str] = frozenset({"swiglu", "swiglu_clamped"})


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return value


def _moe_gate_up_out(intermediate_size: int, activation_fn: MoEActivation) -> int:
    if activation_fn == "gelu_tanh":
        return intermediate_size
    if activation_fn in _GATED_MOE_ACTIVATIONS:
        return 2 * intermediate_size
    raise ValueError(f"Unsupported MoE activation_fn: {activation_fn!r}.")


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
                elem_size = dtype.itemsize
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


def _trellis_proj_fields(
    prefix: str,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    bytes_per_block: int | None,
    slot_bytes: int | None,
) -> dict[str, int | tuple[torch.dtype, Sequence[int]]]:
    if block_size <= 0 or in_features % block_size != 0:
        raise ValueError(
            f"{prefix} in_features ({in_features}) must be divisible by positive block_size ({block_size})."
        )
    if (bytes_per_block is None) == (slot_bytes is None):
        raise ValueError(
            f"{prefix} requires exactly one of bytes_per_block (uniform) or slot_bytes (variable-row)."
        )
    blocks = in_features // block_size
    fields: dict[str, int | tuple[torch.dtype, Sequence[int]]] = {}
    if bytes_per_block is not None:
        fields[f"{prefix}_qdata"] = (torch.uint8, (out_features, blocks, bytes_per_block))
    else:
        assert slot_bytes is not None
        fields[f"{prefix}_qdata"] = slot_bytes
    fields[f"{prefix}_block_scales"] = (torch.uint8, (out_features, blocks))
    fields[f"{prefix}_scale"] = (torch.float32, (out_features,))
    if slot_bytes is not None:
        fields[f"{prefix}_row_offsets"] = (torch.int32, (out_features + 1,))
    return fields


@dataclass(frozen=True, slots=True)
class MoESlotLayout:
    """1-DMA :class:`SlotSchema` + zero-copy `piper_kernels.ops.MoEWeights` bridge."""

    schema: SlotSchema
    logical_dtype: torch.dtype
    group_size: int = 0
    activation_fn: MoEActivation = "swiglu"
    up_first: bool = False
    gate_up_block_size: int = 0
    down_block_size: int = 0
    gate_bound: float | None = None
    up_bound: float | None = None

    @classmethod
    def convrot_int8(
        cls,
        *,
        hidden_size: int,
        intermediate_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        group_size: int = 64,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoESlotLayout:
        """Build a 1-DMA packed `SlotSchema` for `convrot_int8` `MoEWeights`."""
        gate_up_out = _moe_gate_up_out(intermediate_size, activation_fn)
        schema = SlotSchema(
            {
                "gate_up_qdata": (torch.int8, (gate_up_out, hidden_size)),
                "gate_up_scale": (torch.float32, (gate_up_out,)),
                "down_qdata": (torch.int8, (hidden_size, intermediate_size)),
                "down_scale": (torch.float32, (hidden_size,)),
            }
        )
        return cls(
            schema=schema,
            logical_dtype=logical_dtype,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_bound=gate_bound,
            up_bound=up_bound,
        )

    @classmethod
    def convrot_trellis(  # noqa: PLR0913 - mirrors MoEWeights Trellis layout params
        cls,
        *,
        hidden_size: int,
        intermediate_size: int,
        gate_up_block_size: int,
        down_block_size: int,
        gate_up_bytes_per_block: int | None = None,
        down_bytes_per_block: int | None = None,
        gate_up_slot_bytes: int | None = None,
        down_slot_bytes: int | None = None,
        logical_dtype: torch.dtype = torch.bfloat16,
        group_size: int = 64,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoESlotLayout:
        """Build a 1-DMA packed `SlotSchema` for uniform or 2-D variable-row Trellis `MoEWeights`."""
        gate_up_out = _moe_gate_up_out(intermediate_size, activation_fn)
        fields: dict[str, int | tuple[torch.dtype, Sequence[int]]] = {}
        fields.update(
            _trellis_proj_fields(
                "gate_up",
                out_features=gate_up_out,
                in_features=hidden_size,
                block_size=gate_up_block_size,
                bytes_per_block=gate_up_bytes_per_block,
                slot_bytes=gate_up_slot_bytes,
            )
        )
        fields.update(
            _trellis_proj_fields(
                "down",
                out_features=hidden_size,
                in_features=intermediate_size,
                block_size=down_block_size,
                bytes_per_block=down_bytes_per_block,
                slot_bytes=down_slot_bytes,
            )
        )
        return cls(
            schema=SlotSchema(fields),
            logical_dtype=logical_dtype,
            group_size=group_size,
            activation_fn=activation_fn,
            up_first=up_first,
            gate_up_block_size=gate_up_block_size,
            down_block_size=down_block_size,
            gate_bound=gate_bound,
            up_bound=up_bound,
        )

    def wrap_views(self, views: Mapping[str, torch.Tensor]) -> MoEWeights:
        """Wrap an `ExpertPool` slab, scratch, resident, or wave view map as zero-copy `MoEWeights`."""
        return MoEWeights.from_quantized(
            gate_up_qdata=views["gate_up_qdata"],
            gate_up_scale=views["gate_up_scale"],
            down_qdata=views["down_qdata"],
            down_scale=views["down_scale"],
            logical_dtype=self.logical_dtype,
            group_size=self.group_size,
            activation_fn=self.activation_fn,
            up_first=self.up_first,
            gate_up_block_scales=views.get("gate_up_block_scales"),
            down_block_scales=views.get("down_block_scales"),
            gate_up_row_offsets=views.get("gate_up_row_offsets"),
            down_row_offsets=views.get("down_row_offsets"),
            gate_up_block_size=self.gate_up_block_size,
            down_block_size=self.down_block_size,
            gate_bound=self.gate_bound,
            up_bound=self.up_bound,
        )


def _make_strided_views(slab_u8: torch.Tensor, schema: SlotSchema) -> MappingProxyType[str, torch.Tensor]:
    """Build zero-copy native-dtype `[slots, *field_shape]` strided views over `slab_u8`."""
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    flat = slab_u8.reshape(-1)
    views: dict[str, torch.Tensor] = {}
    for f in schema.fields:
        elem_bytes = f.dtype.itemsize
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
        max_slots: int = 0,
        *,
        device: torch.device | str = "cuda",
        scratch_slots: int = 0,
        policy: str = "s3_fifo",
        tickets: TicketRing | None = None,
    ) -> None:
        slots = _require_int(max_slots, "max_slots")
        sc_slots = _require_int(scratch_slots, "scratch_slots")
        if slots < 0:
            raise ValueError("max_slots must be >= 0.")
        if sc_slots < 0:
            raise ValueError("scratch_slots must be >= 0.")
        if slots == 0 and sc_slots > 0:
            raise ValueError(
                "scratch_slots requires max_slots > 0 (or pass scratch_slots to load())."
            )
        self.host = host
        self.schema = schema
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        if self.device.type == "cuda":
            with self._device_ctx():
                self._copy_stream_obj: Any = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._slab: torch.Tensor | None = None
        self._scratch: torch.Tensor | None = None
        self._views: MappingProxyType[str, torch.Tensor] | None = None
        self._scratch_views: MappingProxyType[str, torch.Tensor] | None = None
        self._group_id_to_int: dict[Hashable, int] = {}
        self._group_num_experts: dict[int, int] = {}
        self._gpu_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._raw = _core.ExpertPool(
            host._raw,
            self.tickets._raw,
            schema.record_stride,
            0,
            0,
            0,
            0,
            policy,
        )
        if slots > 0:
            self.load(max_slots=slots, scratch_slots=sc_slots)

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    @property
    def is_loaded(self) -> bool:
        return self._slab is not None

    @property
    def max_slots(self) -> int:
        return 0 if self._slab is None else int(self._slab.shape[0])

    @property
    def scratch_slots(self) -> int:
        return 0 if self._scratch is None else int(self._scratch.shape[0])

    @property
    def total_registered_experts(self) -> int:
        return sum(self._group_num_experts.values())

    @property
    def slot_map_bytes(self) -> int:
        return self.total_registered_experts * 4

    @property
    def vram_bytes(self) -> int:
        if not self.is_loaded:
            return 0
        return (self.max_slots + self.scratch_slots) * self.schema.record_stride + self.slot_map_bytes

    @property
    def views(self) -> Mapping[str, torch.Tensor]:
        if self._views is None:
            raise RuntimeError("ExpertPool is not loaded; call load() first.")
        return self._views

    @property
    def scratch_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._scratch_views

    @property
    def slab(self) -> torch.Tensor:
        if self._slab is None:
            raise RuntimeError("ExpertPool is not loaded; call load() first.")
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

    def slots_for_budget(
        self,
        vram_budget: int,
        *,
        scratch_slots: int = 0,
        cap_to_registered: bool = True,
    ) -> int:
        """Compute how many main slab slots fit in `vram_budget` (accounting for scratch and slot maps)."""
        budget = _require_int(vram_budget, "vram_budget")
        sc = _require_int(scratch_slots, "scratch_slots")
        if budget < 0:
            raise ValueError(f"vram_budget must be >= 0; got {budget}.")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        avail = budget - sc * self.schema.record_stride - self.slot_map_bytes
        if avail <= 0:
            return 0
        slots = avail // self.schema.record_stride
        if cap_to_registered and self.total_registered_experts > 0:
            slots = min(slots, self.total_registered_experts)
        return slots

    def load(
        self,
        *,
        max_slots: int | None = None,
        vram_budget: int | None = None,
        scratch_slots: int = 0,
    ) -> int:
        """Allocate GPU slab, optional scratch slab, and live slot maps (unloading any old slab first).

        Returns the number of allocated main slab slots. Passing neither `max_slots`
        nor `vram_budget` allocates full-VRAM slots for all registered experts.
        """
        if max_slots is not None and vram_budget is not None:
            raise ValueError("Specify at most one of max_slots or vram_budget.")
        sc = _require_int(scratch_slots, "scratch_slots")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")

        if max_slots is not None:
            target_slots = _require_int(max_slots, "max_slots")
            if target_slots <= 0:
                raise ValueError(f"max_slots must be > 0; got {target_slots}.")
        elif vram_budget is not None:
            target_slots = self.slots_for_budget(vram_budget, scratch_slots=sc)
            if target_slots <= 0:
                raise ValueError(
                    f"vram_budget={vram_budget} cannot fit even 1 expert slot "
                    f"(record_stride={self.schema.record_stride}, scratch_slots={sc}, "
                    f"slot_map_bytes={self.slot_map_bytes})."
                )
        else:
            target_slots = self.total_registered_experts
            if target_slots <= 0:
                raise ValueError(
                    "ExpertPool.load() with no max_slots/vram_budget requires registered groups."
                )

        if self.is_loaded:
            self.unload()

        with torch.inference_mode(False), self._device_ctx():
            new_slab = torch.empty(
                (target_slots, self.schema.record_stride), dtype=torch.uint8, device=self.device
            )
            new_scratch = (
                torch.empty((sc, self.schema.record_stride), dtype=torch.uint8, device=self.device)
                if sc > 0
                else None
            )
            new_maps: dict[Hashable, torch.Tensor] = {
                name: torch.full(
                    (self._group_num_experts[gid],), -1, dtype=torch.int32, device=self.device
                )
                for name, gid in self._group_id_to_int.items()
            }
            new_views = _make_strided_views(new_slab, self.schema)
            new_scratch_views = (
                None if new_scratch is None else _make_strided_views(new_scratch, self.schema)
            )
            if self._copy_stream_obj is not None:
                self._copy_stream_obj.wait_stream(torch.cuda.current_stream(self.device))

        self._raw.load(
            int(new_slab.data_ptr()),
            target_slots,
            0 if new_scratch is None else int(new_scratch.data_ptr()),
            sc,
            [(gid, int(new_maps[name].data_ptr())) for name, gid in self._group_id_to_int.items()],
        )
        self._slab = new_slab
        self._scratch = new_scratch
        self._views = new_views
        self._scratch_views = new_scratch_views
        self._gpu_slot_maps = new_maps
        return target_slots

    def unload(self) -> None:
        """Free GPU slab, scratch, and live slot maps while keeping `HostStore` RAM warm."""
        if not self.is_loaded:
            return
        quiesce = [self._compute_stream_handle(), self._copy_stream_handle()]
        self._raw.unload(quiesce)
        self._slab = None
        self._scratch = None
        self._views = None
        self._scratch_views = None
        self._gpu_slot_maps.clear()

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

        gpu_map: torch.Tensor | None = None
        if self.is_loaded:
            with torch.inference_mode(False), self._device_ctx():
                gpu_map = torch.full((len(experts),), -1, dtype=torch.int32, device=self.device)
                if self._copy_stream_obj is not None:
                    self._copy_stream_obj.wait_stream(torch.cuda.current_stream(self.device))
        self._raw.register_group(gid, weight_ids, 0 if gpu_map is None else int(gpu_map.data_ptr()))
        self._group_id_to_int[group_id] = gid
        self._group_num_experts[gid] = len(experts)
        if gpu_map is not None:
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
        assert self._views is not None
        assert self._slab is not None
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
            assert self._views is not None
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
        with self._device_ctx():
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

    def stats(self) -> dict[str, Any]:
        return self._raw.stats()


def _normalize_expert_ids(expert_ids: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(expert_ids, torch.Tensor):
        if expert_ids.numel() == 0:
            return []
        raw = expert_ids.detach().reshape(-1).to("cpu").tolist()
        return [int(x) for x in raw if int(x) >= 0]
    return [int(x) for x in expert_ids if int(x) >= 0]
