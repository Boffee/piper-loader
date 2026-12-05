"""1-DMA packed MoE `ExpertPool`: unified full-VRAM & mapped-host CUDA/HIP Graphs + prefill scratch."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from piper_kernels.ops import MoEActivation, MoEWeights
from piper_kernels.weights import ConvRotTrellisTensor

from . import _core
from .checkpoint import MAX_CPU_VALIDATED_SLOT_BYTES, FileSlice, WeightSource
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

    def __init__(
        self,
        fields: Mapping[str, int | tuple[torch.dtype, Sequence[int]]],
        *,
        record_validator: Callable[[Mapping[str, WeightSource]], None] | None = None,
    ) -> None:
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
        self.record_validator: Callable[[Mapping[str, WeightSource]], None] | None = (
            record_validator
        )


def _trellis_proj_fields(
    prefix: str,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    slot_bytes: int,
) -> dict[str, int | tuple[torch.dtype, Sequence[int]]]:
    if block_size <= 0 or in_features % block_size != 0:
        raise ValueError(
            f"{prefix} in_features ({in_features}) must be divisible by positive block_size ({block_size})."
        )
    sb = _require_int(slot_bytes, f"{prefix}_slot_bytes")
    if sb <= 0 or sb % 4 != 0:
        raise ValueError(f"{prefix}_slot_bytes must be a positive multiple of 4; got {sb}.")
    blocks = in_features // block_size
    return {
        f"{prefix}_qdata": sb,
        f"{prefix}_block_scales": (torch.uint8, (out_features, blocks)),
        f"{prefix}_scale": (torch.float32, (out_features,)),
        f"{prefix}_row_offsets": (torch.int32, (out_features + 1,)),
    }


def _read_bounded_cpu_slot(src: WeightSource, name: str) -> torch.Tensor:
    if src.nbytes > MAX_CPU_VALIDATED_SLOT_BYTES:
        raise ValueError(
            f"Expert metadata field {name!r} byte size ({src.nbytes}) exceeds "
            f"max_bytes limit ({MAX_CPU_VALIDATED_SLOT_BYTES})."
        )
    if isinstance(src, FileSlice):
        return src.read_cpu()
    if src.device.type != "cpu":
        raise ValueError(f"Host tensor {name!r} must live on CPU; got {src.device}.")
    if src.requires_grad:
        raise ValueError(f"Host tensor {name!r} must be frozen (requires_grad=False).")
    return src.detach().contiguous()


def _make_trellis_record_validator(
    *,
    projections: tuple[tuple[str, int, int, int], ...],
    group_size: int,
    logical_dtype: torch.dtype,
) -> Callable[[Mapping[str, WeightSource]], None]:
    """Build a per-expert CPU validator delegating Trellis checks to `piper-kernels`."""

    def _validate(expert_map: Mapping[str, WeightSource]) -> None:
        for prefix, out_features, in_features, block_size in projections:
            ro_name = f"{prefix}_row_offsets"
            qd_name = f"{prefix}_qdata"
            ro_cpu = _read_bounded_cpu_slot(expert_map[ro_name], ro_name)
            if ro_cpu.dtype is not torch.int32 or tuple(ro_cpu.shape) != (out_features + 1,):
                raise ValueError(
                    f"ConvRot Trellis MoE {ro_name} must be 1-D int32 with shape "
                    f"{(out_features + 1,)}, got {ro_cpu.dtype} {tuple(ro_cpu.shape)}."
                )
            base = int(ro_cpu[0].item())
            if base != 0:
                raise ValueError(
                    f"ConvRot Trellis MoE {ro_name} must start at 0 per slot; got {base}."
                )
            blocks = in_features // block_size
            qdata_bytes = int(expert_map[qd_name].nbytes)
            with torch.inference_mode(False):
                shell = ConvRotTrellisTensor.from_storage(
                    {
                        "bitstreams": torch.empty((qdata_bytes,), dtype=torch.uint8, device="meta"),
                        "block_scales": torch.empty(
                            (out_features, blocks), dtype=torch.uint8, device="meta"
                        ),
                        "scale": torch.empty((out_features, 1), dtype=torch.float32, device="meta"),
                        "row_offsets": torch.empty(
                            (out_features + 1,), dtype=torch.int32, device="meta"
                        ),
                    },
                    {"block_size": block_size, "group_size": group_size, "dtype": logical_dtype},
                )
            shell.validate_cpu_slots({"row_offsets": ro_cpu})

    return _validate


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
        gate_up_slot_bytes: int,
        down_slot_bytes: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        group_size: int = 64,
        activation_fn: MoEActivation = "swiglu",
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
    ) -> MoESlotLayout:
        """Build a 1-DMA packed `SlotSchema` for 4-byte-aligned 1-D variable-row Trellis `MoEWeights`."""
        gate_up_out = _moe_gate_up_out(intermediate_size, activation_fn)
        fields: dict[str, int | tuple[torch.dtype, Sequence[int]]] = {}
        fields.update(
            _trellis_proj_fields(
                "gate_up",
                out_features=gate_up_out,
                in_features=hidden_size,
                block_size=gate_up_block_size,
                slot_bytes=gate_up_slot_bytes,
            )
        )
        fields.update(
            _trellis_proj_fields(
                "down",
                out_features=hidden_size,
                in_features=intermediate_size,
                block_size=down_block_size,
                slot_bytes=down_slot_bytes,
            )
        )
        validator = _make_trellis_record_validator(
            projections=(
                ("gate_up", gate_up_out, hidden_size, gate_up_block_size),
                ("down", hidden_size, intermediate_size, down_block_size),
            ),
            group_size=group_size,
            logical_dtype=logical_dtype,
        )
        return cls(
            schema=SlotSchema(fields, record_validator=validator),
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
        is_trellis = self.gate_up_block_size > 0 or self.down_block_size > 0
        if is_trellis and isinstance(views, _SlabViews):
            gate_up_qdata = views.flat_slab
            down_qdata = views.flat_slab
            gate_up_slot_offsets = views.slot_offsets.get("gate_up_qdata")
            down_slot_offsets = views.slot_offsets.get("down_qdata")
        else:
            gate_up_qdata = views["gate_up_qdata"]
            down_qdata = views["down_qdata"]
            gate_up_slot_offsets = views.get("gate_up_slot_offsets")
            down_slot_offsets = views.get("down_slot_offsets")
        return MoEWeights.from_quantized(
            gate_up_qdata=gate_up_qdata,
            gate_up_scale=views["gate_up_scale"],
            down_qdata=down_qdata,
            down_scale=views["down_scale"],
            logical_dtype=self.logical_dtype,
            group_size=self.group_size,
            activation_fn=self.activation_fn,
            up_first=self.up_first,
            gate_up_block_scales=views.get("gate_up_block_scales"),
            down_block_scales=views.get("down_block_scales"),
            gate_up_row_offsets=views.get("gate_up_row_offsets"),
            down_row_offsets=views.get("down_row_offsets"),
            gate_up_slot_offsets=gate_up_slot_offsets,
            down_slot_offsets=down_slot_offsets,
            gate_up_block_size=self.gate_up_block_size,
            down_block_size=self.down_block_size,
            gate_bound=self.gate_bound,
            up_bound=self.up_bound,
        )


class _SlabViews(Mapping[str, torch.Tensor]):
    """Zero-copy per-field strided views over one slab plus static 1-D `slot_offsets`."""

    __slots__ = ("_fields", "flat_slab", "slot_offsets")

    def __init__(
        self,
        fields: Mapping[str, torch.Tensor],
        flat_slab: torch.Tensor,
        slot_offsets: Mapping[str, torch.Tensor],
    ) -> None:
        self._fields = MappingProxyType(dict(fields))
        self.flat_slab = flat_slab
        self.slot_offsets = MappingProxyType(dict(slot_offsets))

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __repr__(self) -> str:
        return repr(self._fields)


def _make_strided_views(slab_u8: torch.Tensor, schema: SlotSchema) -> _SlabViews:
    """Build zero-copy native-dtype `[slots, *field_shape]` views + static `slot_offsets` over `slab_u8`."""
    num_slots, stride_bytes = int(slab_u8.shape[0]), int(slab_u8.shape[1])
    flat = slab_u8.view(-1)
    views: dict[str, torch.Tensor] = {}
    slot_offsets: dict[str, torch.Tensor] = {}
    slot_bases: torch.Tensor | None = None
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
        if f.variable_bytes:
            if slot_bases is None:
                slot_bases = (
                    torch.arange(num_slots, dtype=torch.int64, device=slab_u8.device) * stride_bytes
                )
            slot_offsets[f.name] = slot_bases if f.record_offset == 0 else slot_bases + f.record_offset
    return _SlabViews(views, flat, slot_offsets)


@dataclass(frozen=True, slots=True)
class ExpertViews:
    """Stable VRAM and/or GPU-mapped pinned host views & slot maps (CUDA/HIP Graph safe)."""

    vram_views: Mapping[str, torch.Tensor] | None
    host_views: Mapping[str, torch.Tensor] | None
    vram_slot_maps: Mapping[Hashable, torch.Tensor]
    host_slot_maps: Mapping[Hashable, torch.Tensor]
    hit_counts: Mapping[Hashable, torch.Tensor]
    vram_slab: torch.Tensor | None
    host_slab: torch.Tensor | None
    record_stride: int


@dataclass(frozen=True, slots=True)
class ExpertWave:
    """One ready wave of VRAM-resident or prefill-scratch experts."""

    index: int
    group_id: Hashable
    expert_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    expert_to_slot: torch.Tensor
    views: Mapping[str, torch.Tensor]
    is_hit_wave: bool
    in_scratch: bool


class ExpertPool:
    """Exclusive VRAM + GPU-mapped pinned host MoE expert pool with prefill scratch streaming."""

    def __init__(
        self,
        host: HostStore,
        schema: SlotSchema,
        *,
        device: torch.device | str = "cuda",
        policy: str = "s3_fifo",
        tickets: TicketRing | None = None,
    ) -> None:
        self.host = host
        self.schema = schema
        self.device = resolve_device(device)
        self.tickets = resolve_ticket_ring(host, self.device, tickets)
        if self.device.type == "cuda":
            with self._device_ctx():
                self._copy_stream_obj: Any = torch.cuda.Stream(device=self.device)
        else:
            self._copy_stream_obj = None

        self._vram_slab: torch.Tensor | None = None
        self._scratch: torch.Tensor | None = None
        self._host_slab: torch.Tensor | None = None
        self._vram_views: _SlabViews | None = None
        self._scratch_views: _SlabViews | None = None
        self._host_views: _SlabViews | None = None
        self._vram_maps_buf: torch.Tensor | None = None
        self._host_maps_buf: torch.Tensor | None = None
        self._hit_counts_buf: torch.Tensor | None = None
        self._vram_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._host_slot_maps: dict[Hashable, torch.Tensor] = {}
        self._hit_counts: dict[Hashable, torch.Tensor] = {}

        self._group_id_to_int: dict[Hashable, int] = {}
        self._group_slices: dict[Hashable, tuple[int, int]] = {}
        self._total_experts: int = 0

        self._raw = _core.ExpertPool(
            host._raw,
            self.tickets._raw,
            schema.record_stride,
            policy,
        )

    def _device_ctx(self) -> contextlib.AbstractContextManager[Any]:
        return (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    @property
    def is_loaded(self) -> bool:
        return self._vram_slab is not None or self._host_slab is not None

    @property
    def is_all_vram(self) -> bool:
        return self._vram_slab is not None and self._host_slab is None

    @property
    def max_slots(self) -> int:
        return 0 if self._vram_slab is None else int(self._vram_slab.shape[0])

    @property
    def host_slots(self) -> int:
        return 0 if self._host_slab is None else int(self._host_slab.shape[0])

    @property
    def scratch_slots(self) -> int:
        return 0 if self._scratch is None else int(self._scratch.shape[0])

    @property
    def total_registered_experts(self) -> int:
        return self._total_experts

    @property
    def slot_map_bytes(self) -> int:
        return self._total_experts * 4

    @property
    def _slot_offset_bytes_per_slot(self) -> int:
        return 8 * sum(1 for f in self.schema.fields if f.variable_bytes)

    def _vram_bytes_for(self, target_slots: int, scratch_slots: int) -> int:
        cold = max(0, self._total_experts - target_slots)
        is_hybrid = target_slots > 0 and cold > 0
        host_slots = cold + 1 if is_hybrid else cold
        map_mult = 3 if is_hybrid else 1
        return (
            (target_slots + scratch_slots) * self.schema.record_stride
            + map_mult * self.slot_map_bytes
            + (target_slots + scratch_slots + host_slots) * self._slot_offset_bytes_per_slot
        )

    @property
    def vram_bytes(self) -> int:
        if not self.is_loaded:
            return 0
        return self._vram_bytes_for(self.max_slots, self.scratch_slots)

    @property
    def mapped_host_bytes(self) -> int:
        return self.host_slots * self.schema.record_stride

    @property
    def vram_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._vram_views

    @property
    def host_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._host_views

    @property
    def scratch_views(self) -> Mapping[str, torch.Tensor] | None:
        return self._scratch_views

    @property
    def vram_slab(self) -> torch.Tensor | None:
        return self._vram_slab

    @property
    def host_slab(self) -> torch.Tensor | None:
        return self._host_slab

    @property
    def record_stride(self) -> int:
        return self.schema.record_stride

    @property
    def vram_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_experts]` tables for VRAM slots (empty in 0-VRAM mode)."""
        return MappingProxyType(self._vram_slot_maps)

    @property
    def host_slot_maps(self) -> Mapping[Hashable, torch.Tensor]:
        """Live complementary device `int32[num_experts]` tables for mapped-host slots."""
        return MappingProxyType(self._host_slot_maps)

    @property
    def hit_counts(self) -> Mapping[Hashable, torch.Tensor]:
        """Live device `int32[num_experts]` hit counters consumed and zeroed by `promote()`."""
        return MappingProxyType(self._hit_counts)

    def _copy_stream_handle(self) -> int:
        return int(self._copy_stream_obj.cuda_stream) if self._copy_stream_obj is not None else 2

    def _compute_stream_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def _slice_flat(self, buf: torch.Tensor | None) -> dict[Hashable, torch.Tensor]:
        if buf is None:
            return {}
        return {name: buf[off : off + cnt] for name, (off, cnt) in self._group_slices.items()}

    def slots_for_budget(
        self,
        vram_budget: int,
        *,
        scratch_slots: int = 0,
        cap_to_registered: bool = True,
    ) -> int:
        """Compute how many main VRAM slab slots fit in `vram_budget`."""
        budget = _require_int(vram_budget, "vram_budget")
        sc = _require_int(scratch_slots, "scratch_slots")
        if budget < 0:
            raise ValueError(f"vram_budget must be >= 0; got {budget}.")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")
        stride = self.schema.record_stride
        off = self._slot_offset_bytes_per_slot
        slot_unit = stride + off
        total = self._total_experts
        if total > 0 and budget >= self._vram_bytes_for(total, sc):
            if cap_to_registered:
                return total
            return (budget - sc * slot_unit - self.slot_map_bytes) // slot_unit
        if total == 0:
            avail = budget - sc * slot_unit
            return 0 if avail <= 0 else avail // slot_unit
        avail = budget - sc * slot_unit - 3 * self.slot_map_bytes - (total + 1) * off
        if avail <= 0:
            return 0
        return avail // stride

    def _resolve_target_slots(
        self,
        *,
        max_slots: int | None,
        vram_budget: int | None,
        sc: int,
    ) -> int:
        total = self._total_experts
        if total <= 0:
            raise ValueError("ExpertPool.load() requires at least one registered group.")
        if max_slots is not None:
            target = _require_int(max_slots, "max_slots")
            if target < 0:
                raise ValueError(f"max_slots must be >= 0; got {target}.")
            return target
        if vram_budget is not None:
            budget = _require_int(vram_budget, "vram_budget")
            target = self.slots_for_budget(budget, scratch_slots=sc)
            min_bytes = self._vram_bytes_for(target, sc)
            if budget < min_bytes:
                raise ValueError(
                    f"vram_budget={budget} cannot fit slot maps/scratch ({min_bytes}B required)."
                )
            return target
        return total

    def load(
        self,
        *,
        max_slots: int | None = None,
        vram_budget: int | None = None,
        scratch_slots: int = 0,
    ) -> int:
        """Allocate VRAM, optional scratch, and automatic mapped-host fallback slabs.

        Unloads any existing slabs first (zero 2x peak VRAM spike). Experts that
        fit in VRAM are loaded directly into the VRAM slab; any remaining experts
        are placed exclusively in a single GPU-mapped pinned host slab (`1.0x`
        placement + 1 spare slot for zero-memcpy `promote()` swaps).

        Returns the number of allocated main VRAM slab slots (`0` in 0-VRAM mode).
        """
        if max_slots is not None and vram_budget is not None:
            raise ValueError("Specify at most one of max_slots or vram_budget.")
        sc = _require_int(scratch_slots, "scratch_slots")
        if sc < 0:
            raise ValueError(f"scratch_slots must be >= 0; got {sc}.")

        target_slots = self._resolve_target_slots(
            max_slots=max_slots, vram_budget=vram_budget, sc=sc
        )
        cold = max(0, self._total_experts - target_slots)
        is_hybrid = target_slots > 0 and cold > 0
        host_slots = cold + 1 if is_hybrid else cold

        if host_slots > 0:
            if self.device.type == "cpu" and self.host.runtime.backend != "fake":
                raise ValueError("Mapped host fallback on device='cpu' requires GpuRuntime.fake().")
            if self.device.type == "cuda" and self.host.runtime.backend == "fake":
                raise ValueError("Mapped host fallback on CUDA/HIP requires a real GpuRuntime.")

        if self.is_loaded or bool(self._raw.stats()["poisoned"]):
            self.unload()

        stride = self.schema.record_stride
        dev_idx = 0 if self.device.type != "cuda" else int(self.device.index or 0)
        host_buf = (
            self.host.runtime.alloc_mapped_host(host_slots * stride) if host_slots > 0 else None
        )

        with torch.inference_mode(False), self._device_ctx():
            new_slab = (
                torch.empty((target_slots, stride), dtype=torch.uint8, device=self.device)
                if target_slots > 0
                else None
            )
            new_scratch = (
                torch.empty((sc, stride), dtype=torch.uint8, device=self.device) if sc > 0 else None
            )
            new_host_slab = (
                torch.from_dlpack(host_buf.as_dlpack(dev_idx)).view(host_slots, stride)
                if host_buf is not None
                else None
            )
            new_vram_views = None if new_slab is None else _make_strided_views(new_slab, self.schema)
            new_scratch_views = (
                None if new_scratch is None else _make_strided_views(new_scratch, self.schema)
            )
            new_host_views = (
                None if new_host_slab is None else _make_strided_views(new_host_slab, self.schema)
            )
            new_vram_maps_buf = (
                torch.full((self._total_experts,), -1, dtype=torch.int32, device=self.device)
                if target_slots > 0
                else None
            )
            new_host_maps_buf = (
                torch.full((self._total_experts,), -1, dtype=torch.int32, device=self.device)
                if host_slots > 0
                else None
            )
            new_hit_counts_buf = (
                torch.zeros((self._total_experts,), dtype=torch.int32, device=self.device)
                if is_hybrid
                else None
            )
            if self._copy_stream_obj is not None:
                self._copy_stream_obj.wait_stream(torch.cuda.current_stream(self.device))
                if new_scratch is not None:
                    new_scratch.record_stream(self._copy_stream_obj)

        self._raw.load(
            0 if new_slab is None else int(new_slab.data_ptr()),
            target_slots,
            0 if new_scratch is None else int(new_scratch.data_ptr()),
            sc,
            host_buf,
            host_slots,
            0 if new_vram_maps_buf is None else int(new_vram_maps_buf.data_ptr()),
            0 if new_host_maps_buf is None else int(new_host_maps_buf.data_ptr()),
            0 if new_hit_counts_buf is None else int(new_hit_counts_buf.data_ptr()),
            self._copy_stream_handle(),
        )
        self._vram_slab = new_slab
        self._scratch = new_scratch
        self._host_slab = new_host_slab
        self._vram_views = new_vram_views
        self._scratch_views = new_scratch_views
        self._host_views = new_host_views
        self._vram_maps_buf = new_vram_maps_buf
        self._host_maps_buf = new_host_maps_buf
        self._hit_counts_buf = new_hit_counts_buf
        self._vram_slot_maps = self._slice_flat(new_vram_maps_buf)
        self._host_slot_maps = self._slice_flat(new_host_maps_buf)
        self._hit_counts = self._slice_flat(new_hit_counts_buf)
        return target_slots

    def unload(self) -> None:
        """Free GPU slabs, mapped host slab, and poisoned state while keeping groups registered."""
        if not self.is_loaded and not bool(self._raw.stats()["poisoned"]):
            return
        self._raw.unload([self._compute_stream_handle(), self._copy_stream_handle()])
        self._vram_slab = None
        self._scratch = None
        self._host_slab = None
        self._vram_views = None
        self._scratch_views = None
        self._host_views = None
        self._vram_maps_buf = None
        self._host_maps_buf = None
        self._hit_counts_buf = None
        self._vram_slot_maps.clear()
        self._host_slot_maps.clear()
        self._hit_counts.clear()

    def _validate_expert_fields(
        self,
        idx: int,
        expert_map: Mapping[str, WeightSource],
    ) -> list[tuple[int, WeightSource]]:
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
        if self.schema.record_validator is not None:
            self.schema.record_validator(expert_map)
        return fields

    def register_group(
        self,
        group_id: Hashable,
        experts: Sequence[Mapping[str, WeightSource]],
    ) -> None:
        """Register one MoE layer's experts as 1-DMA packed records while unloaded."""
        if self.is_loaded:
            raise RuntimeError(
                "cannot register_group while ExpertPool is loaded; call unload() first."
            )
        if group_id in self._group_id_to_int:
            raise ValueError(f"Expert group {group_id!r} already registered.")
        if not experts:
            raise ValueError("experts must be non-empty.")

        gid = len(self._group_id_to_int)
        validated_fields = [
            self._validate_expert_fields(idx, expert_map) for idx, expert_map in enumerate(experts)
        ]

        weight_ids: list[int] = []
        try:
            for fields in validated_fields:
                weight_ids.append(
                    self.host.register_packed_record(self.schema.record_stride, fields)
                )
            self._raw.register_group(gid, weight_ids)
        except BaseException:
            for wid in weight_ids:
                with contextlib.suppress(Exception):
                    self.host.unregister(wid)
            raise
        self._group_id_to_int[group_id] = gid
        self._group_slices[group_id] = (self._total_experts, len(experts))
        self._total_experts += len(experts)

    def _resolve_names(self, groups: Iterable[Hashable] | None) -> list[Hashable]:
        if groups is None:
            return list(self._group_id_to_int.keys())
        names = list(dict.fromkeys(groups))
        for g in names:
            if g not in self._group_id_to_int:
                raise KeyError(g)
        return names

    @contextlib.contextmanager
    def views(self, groups: Iterable[Hashable] | None = None) -> Iterator[ExpertViews]:
        """Borrow graph-safe VRAM and/or mapped-host views & complementary slot maps.

        Performs zero GPU allocations, zero syncs, and zero per-layer Rust calls
        during forward. Between graph replays, call :meth:`promote` to swap hot
        mapped-host experts into VRAM in place without recapturing graphs.
        """
        names = self._resolve_names(groups)
        comp_s = self._compute_stream_handle()
        self._raw.begin_session()
        try:
            yield ExpertViews(
                vram_views=self._vram_views,
                host_views=self._host_views,
                vram_slot_maps=MappingProxyType(
                    {g: self._vram_slot_maps[g] for g in names if g in self._vram_slot_maps}
                ),
                host_slot_maps=MappingProxyType(
                    {g: self._host_slot_maps[g] for g in names if g in self._host_slot_maps}
                ),
                hit_counts=MappingProxyType(
                    {g: self._hit_counts[g] for g in names if g in self._hit_counts}
                ),
                vram_slab=self._vram_slab,
                host_slab=self._host_slab,
                record_stride=self.schema.record_stride,
            )
        finally:
            self._raw.end_session(comp_s)

    def promote(self, *, max_promotions: int = 8) -> int:
        """Step-boundary adaptive promotion: consume GPU `hit_counts` and swap hot host experts into VRAM."""
        limit = _require_int(max_promotions, "max_promotions")
        if limit < 0:
            raise ValueError(f"max_promotions must be >= 0; got {limit}.")
        return self._raw.promote(limit, self._copy_stream_handle(), self._compute_stream_handle())

    @contextlib.contextmanager
    def waves(
        self,
        group_id: Hashable,
        expert_ids: Sequence[int] | torch.Tensor,
    ) -> Iterator[Iterator[ExpertWave]]:
        """Prefill wave iterator: executes VRAM hits first, then streams misses via scratch."""
        gid = self._group_id_to_int[group_id]
        comp_s = self._compute_stream_handle()
        copy_s = self._copy_stream_handle()

        def _gen() -> Generator[ExpertWave]:
            ids = _normalize_expert_ids(expert_ids)
            if not ids:
                return
            hit_pairs, remaining = self._raw.acquire_vram_hits(gid, ids)
            wave_idx = 0
            if hit_pairs:
                assert self._vram_views is not None
                hit_sids = tuple(s for _, s in hit_pairs)
                try:
                    wave_map = (
                        self._vram_slot_maps[group_id]
                        if not remaining
                        else self._build_wave_map(group_id, hit_pairs)
                    )
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in hit_pairs),
                        slot_ids=hit_sids,
                        expert_to_slot=wave_map,
                        views=self._vram_views,
                        is_hit_wave=True,
                        in_scratch=False,
                    )
                finally:
                    self._raw.end_session(comp_s)
                wave_idx += 1

            while remaining:
                pairs, remaining = self._raw.stage_scratch(gid, remaining, copy_s, comp_s)
                if not pairs:
                    raise RuntimeError(
                        f"No available scratch slots for group {group_id!r} experts {remaining}."
                    )
                assert self._scratch_views is not None
                sids = tuple(s for _, s in pairs)
                try:
                    yield ExpertWave(
                        index=wave_idx,
                        group_id=group_id,
                        expert_ids=tuple(e for e, _ in pairs),
                        slot_ids=sids,
                        expert_to_slot=self._build_wave_map(group_id, pairs),
                        views=self._scratch_views,
                        is_hit_wave=False,
                        in_scratch=True,
                    )
                finally:
                    self._raw.release_scratch(list(sids), comp_s)
                wave_idx += 1

        gen = _gen()
        try:
            yield gen
        finally:
            gen.close()

    def _build_wave_map(self, group_id: Hashable, pairs: Sequence[tuple[int, int]]) -> torch.Tensor:
        _, num_e = self._group_slices[group_id]
        mapping = [-1] * num_e
        for eid, sid in pairs:
            mapping[eid] = sid
        with self._device_ctx():
            return torch.tensor(mapping, dtype=torch.int32, device=self.device)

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
