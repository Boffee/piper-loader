"""Table layout inspection, GPU staging buffer allocation, row evaluation, and buffer staging."""

from __future__ import annotations

import contextlib
import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch
import torch.nn.functional as F
from piper_kernels.weights import QuantizedWeight, SlotSpan
from torch import nn

from . import _core
from ._packing import ParamTarget, align_up, packed_field_offsets
from ._quantized import RegisteredQuantized
from ._staging import MailboxHandle, StreamPair, device_ctx
from .checkpoint import FileTensor, QuantizedWeightSpec, _read_bounded_cpu_slot
from .host_store import _tensor_to_bytes

_INT32_MAX = (1 << 31) - 1

_INT_INDEX_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8}
)


@dataclass(frozen=True)
class TableStats:
    """Observable runtime statistics for `ModelLoader(offload_tables=...)`."""

    num_tables: int
    num_resident_tables: int
    num_streamed_tables: int
    num_open_files: int
    max_cached_rows: int
    num_cached_rows: int
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    disk_reads: int
    io_ops: int
    deduped_rows: int


@dataclass(frozen=True)
class _QuantizedFieldLayout:
    name: str
    dtype: torch.dtype
    row_shape: tuple[int, ...]
    row_bytes: int


@dataclass(frozen=True)
class _QuantizedTableLayout:
    weight_type: type[QuantizedWeight]
    metadata: Mapping[str, object]
    fields: tuple[_QuantizedFieldLayout, ...]
    shared_cpu: Mapping[str, torch.Tensor]
    shared_bytes: int


@dataclass
class TableEntry:
    table_id: int
    module: nn.Module
    targets: tuple[ParamTarget, ...]
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    logical_shape: tuple[int, ...]
    row_shape: tuple[int, ...]
    dtype: torch.dtype
    row_bytes: int
    full_vram_bytes: int
    shared_vram_bytes: int
    layout_key: tuple[object, ...]
    src: FileTensor | QuantizedWeightSpec
    quant: _QuantizedTableLayout | None
    resident_entry_id: int | None = None
    resident_reg: RegisteredQuantized | None = None
    resident_tensor: torch.Tensor | None = None
    shared_dev: Mapping[str, torch.Tensor] | None = None


@dataclass
class TableBuffer:
    layout_key: tuple[object, ...]
    num_rows: int
    backing: torch.Tensor
    wrapped: torch.Tensor
    owned_gpu_tensors: tuple[torch.Tensor, ...]
    slab_tensors: tuple[torch.Tensor, ...]
    unpad_copies: tuple[tuple[torch.Tensor, torch.Tensor, int], ...]
    vram_bytes: int
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None
    has_reader: bool = False


def validate_table_ids(ids: object) -> torch.Tensor:
    if not isinstance(ids, torch.Tensor) or isinstance(ids, QuantizedWeight):
        raise TypeError(f"ids must be a plain integer torch.Tensor; got {type(ids).__name__}.")
    if ids.layout != torch.strided or ids.is_nested:
        raise ValueError("ids tensor must be a dense strided tensor.")
    if ids.dtype not in _INT_INDEX_DTYPES:
        raise TypeError(f"ids must have an integer dtype; got {ids.dtype}.")
    return ids


def normalize_cpu_ids_flat(ids: torch.Tensor) -> torch.Tensor:
    flat = ids.detach().reshape(-1)
    if (
        flat.device.type == "cpu"
        and flat.dtype is torch.int64
        and flat.is_contiguous()
        and not flat.is_neg()
        and (flat.nbytes == 0 or flat.data_ptr() % 8 == 0)
    ):
        if flat.nbytes > 0 and flat.storage_offset() * 8 + flat.nbytes > flat.untyped_storage().nbytes():
            raise ValueError("table ids tensor exceeds backing storage size.")
        return flat
    cpu = flat.to(device="cpu", dtype=torch.int64)
    if cpu.is_neg():
        cpu = cpu.resolve_neg()
    cpu = cpu.contiguous()
    if cpu.nbytes > 0 and cpu.data_ptr() % 8 != 0:
        cpu = cpu.clone()
    return cpu


def _inspect_quantized_table(
    spec: QuantizedWeightSpec,
) -> tuple[list[_QuantizedFieldLayout], list[_core.FileTensor], dict[str, torch.Tensor], dict[str, object]]:
    if spec.needs_transcode:
        raise ValueError(
            f"QuantizedWeightSpec specifies active_type={spec.resolved_active_type.__name__} != "
            f"weight_type={spec.weight_type.__name__}; offload_tables wraps weights zero-copy."
        )
    if spec.ndim < 1 or spec.shape[0] <= 0:
        raise ValueError(f"QuantizedWeightSpec tables must have ndim >= 1 and >= 1 row; got shape {spec.shape}.")
    num_rows = int(spec.shape[0])
    shell = spec.to_meta()
    cpu_slots = spec._validate_cpu_slots()
    plan0 = shell.row_slice_plan(0, 1, cpu_slots=cpu_slots or None)
    plan1 = shell.row_slice_plan(1, 2, cpu_slots=cpu_slots or None) if num_rows >= 2 else None
    if plan1 is not None and (
        plan1.slots.keys() != plan0.slots.keys() or dict(plan1.metadata) != dict(plan0.metadata)
    ):
        raise ValueError("offload_tables only supports fixed-row QuantizedWeightSpec with uniform metadata.")

    fields: list[_QuantizedFieldLayout] = []
    raw_fields: list[_core.FileTensor] = []
    shared: dict[str, torch.Tensor] = {}
    for slot_name, span0 in plan0.slots.items():
        if slot_name not in spec.storage:
            raise RuntimeError(
                f"{spec.weight_type.__name__} row_slice_plan referenced unknown slot {slot_name!r}."
            )
        src = spec.storage[slot_name]
        if span0 is None:
            if plan1 is not None and plan1.slots.get(slot_name) is not None:
                raise ValueError(f"QuantizedWeightSpec slot {slot_name!r} has non-uniform shared slice plan.")
            shared[slot_name] = _read_bounded_cpu_slot(src, slot_name)
            continue
        if not isinstance(span0, SlotSpan) or span0.offset != 0 or not span0.shape or span0.shape[0] != 1:
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} is not fixed-row)."
            )
        slot_row_shape = tuple(int(d) for d in span0.shape[1:])
        slot_row_elems = math.prod(slot_row_shape)
        if plan1 is not None and plan1.slots.get(slot_name) != SlotSpan(slot_row_elems, span0.shape):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} has variable stride)."
            )
        if not isinstance(src, FileTensor):
            raise ValueError(
                f"offload_tables requires disk-backed FileTensor for per-row slot {slot_name!r}; "
                f"got {type(src).__name__}."
            )
        if tuple(src.shape) != (num_rows, *slot_row_shape):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} shape "
                f"{tuple(src.shape)} != expected {(num_rows, *slot_row_shape)})."
            )
        fields.append(
            _QuantizedFieldLayout(
                name=slot_name,
                dtype=src.dtype,
                row_shape=slot_row_shape,
                row_bytes=slot_row_elems * src.dtype.itemsize,
            )
        )
        raw_fields.append(src._raw)
    if not fields:
        raise ValueError("QuantizedWeightSpec must have at least one per-row storage slot.")
    return fields, raw_fields, shared, dict(plan0.metadata)


def _quantized_buffer_owned_storage(
    wrapper: QuantizedWeight,
    backing: torch.Tensor,
    shared_dev: Mapping[str, torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Collect unique device tensors owned by a staging wrapper (excluding `_shared_dev`) and sum bytes."""
    shared_ptrs = {int(t.untyped_storage().data_ptr()) for t in shared_dev.values()}
    seen: set[int] = {int(backing.untyped_storage().data_ptr())}
    owned: list[torch.Tensor] = [backing]
    total = int(backing.untyped_storage().nbytes())
    names, _ = wrapper.__tensor_flatten__()
    for name in names:
        t = getattr(wrapper, name, None)
        if isinstance(t, torch.Tensor) and t.device.type != "meta":
            s = t.untyped_storage()
            ptr = int(s.data_ptr())
            if ptr not in shared_ptrs and ptr not in seen:
                seen.add(ptr)
                owned.append(t)
                total += int(s.nbytes())
    return tuple(owned), total


def eval_resident_weight(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate a resident table weight (plain `Tensor` or `QuantizedWeight`) for any-rank `ids`."""
    if isinstance(weight, QuantizedWeight):
        idx = ids if ids.device == weight.device else ids.to(device=weight.device)
        if idx.dtype not in (torch.int32, torch.int64):
            idx = idx.to(torch.int64)
        return F.embedding(idx, weight)
    out_shape = (*ids.shape, *weight.shape[1:])
    if ids.numel() == 0 or weight.device.type == "meta":
        return torch.empty(out_shape, dtype=weight.dtype, device=weight.device)
    flat = ids.reshape(-1)
    if flat.device != weight.device:
        flat = flat.to(device=weight.device)
    if flat.dtype is not torch.int64:
        flat = flat.to(torch.int64)
    return weight.index_select(0, flat).reshape(out_shape)


def eval_standalone_table_module(module: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate an unbound resident table module when `loader is None` or outside `offload_tables`."""
    if isinstance(module, nn.Embedding):
        return eval_resident_weight(module.weight, ids)
    tensors = [
        t
        for _, t in (
            *module.named_parameters(recurse=False, remove_duplicate=False),
            *module.named_buffers(recurse=False, remove_duplicate=False),
        )
    ]
    if len(tensors) != 1:
        raise ValueError(
            f"Table module {type(module).__name__} must have exactly 1 weight tensor; "
            f"found {len(tensors)}."
        )
    return eval_resident_weight(tensors[0], ids)


def _shared_layout_signature(shared_cpu: Mapping[str, torch.Tensor]) -> tuple[object, ...]:
    return tuple(
        (k, str(v.dtype), tuple(v.shape), _tensor_to_bytes(v))
        for k, v in sorted(shared_cpu.items())
    )


def build_table_entry(
    table_id: int,
    mod: nn.Module,
    full_name: str,
    targets: tuple[ParamTarget, ...],
    placeholder: torch.Tensor,
    src: FileTensor | QuantizedWeightSpec,
) -> tuple[TableEntry, list[_core.FileTensor]]:
    if isinstance(src, QuantizedWeightSpec):
        q_fields, q_raw_fields, shared_cpu, meta0 = _inspect_quantized_table(src)
        with torch.inference_mode(False):
            shared_clean = {
                k: v.detach().to(device="cpu", copy=True) for k, v in shared_cpu.items()
            }
        shared_bytes = sum(int(v.nbytes) for v in shared_clean.values())
        q_layout: _QuantizedTableLayout | None = _QuantizedTableLayout(
            weight_type=src.weight_type,
            metadata=MappingProxyType(meta0),
            fields=tuple(q_fields),
            shared_cpu=MappingProxyType(shared_clean),
            shared_bytes=shared_bytes,
        )
        row_bytes = sum(f.row_bytes for f in q_fields)
        logical_shape = tuple(int(d) for d in src.shape)
        full_vram_bytes = sum(
            slot.dtype.itemsize * math.prod(int(d) for d in slot.shape)
            for slot in src.storage.values()
        )
        layout_key: tuple[object, ...] = (
            "quant",
            src.weight_type,
            tuple((f.name, str(f.dtype), f.row_shape) for f in q_fields),
            tuple(sorted((k, repr(v)) for k, v in meta0.items())),
            _shared_layout_signature(shared_clean),
        )
        raw_fields = q_raw_fields
        dtype = src.dtype
    else:
        if src.ndim < 1:
            raise ValueError(f"offload_tables tensor {full_name!r} must have ndim >= 1.")
        q_layout = None
        shared_bytes = 0
        logical_shape = tuple(int(d) for d in src.shape)
        row_bytes = math.prod(logical_shape[1:]) * src.dtype.itemsize
        full_vram_bytes = int(src.nbytes)
        layout_key = ("dense", logical_shape[1:], str(src.dtype))
        raw_fields = [src._raw]
        dtype = src.dtype

    if logical_shape[0] > _INT32_MAX:
        raise ValueError(
            f"offload_tables table {full_name!r} has {logical_shape[0]} rows, "
            f"exceeding the supported maximum of {_INT32_MAX} rows."
        )

    entry = TableEntry(
        table_id=table_id,
        module=mod,
        targets=targets,
        placeholder_shape=tuple(int(d) for d in placeholder.shape),
        placeholder_dtype=placeholder.dtype,
        logical_shape=logical_shape,
        row_shape=logical_shape[1:],
        dtype=dtype,
        row_bytes=row_bytes,
        full_vram_bytes=full_vram_bytes,
        shared_vram_bytes=shared_bytes,
        layout_key=layout_key,
        src=src,
        quant=q_layout,
    )
    return entry, raw_fields


def _make_field_slab(
    device: torch.device, field_view: torch.Tensor, num_rows: int, row_bytes: int
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int] | None, int]:
    if num_rows == 0:
        return torch.empty((0, align_up(row_bytes, 4)), dtype=torch.uint8, device=device), None, 0
    u8 = field_view.reshape(num_rows, -1).view(torch.uint8)
    if row_bytes % 4 == 0:
        return u8, None, 0
    padded_w = align_up(row_bytes, 16)
    pad = torch.empty((num_rows, padded_w), dtype=torch.uint8, device=device)
    extra_vram_bytes = 0 if device.type == "meta" else int(pad.nbytes)
    return pad, (u8, pad, row_bytes), extra_vram_bytes


def alloc_table_buffer(device: torch.device, entry: TableEntry, num_rows: int) -> TableBuffer:
    with torch.inference_mode(False), device_ctx(device):
        ready_ev = torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        reader_ev = torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        q = entry.quant
        if q is not None:
            offs, total_packed = packed_field_offsets([f.row_bytes for f in q.fields], num_rows)
            backing = torch.empty((total_packed,), dtype=torch.uint8, device=device)
            views: dict[str, torch.Tensor] = {}
            slabs: list[torch.Tensor] = []
            unpads: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            extra_owned: list[torch.Tensor] = []
            extra_vram_bytes = 0
            for f, off in zip(q.fields, offs, strict=True):
                field_bytes = num_rows * f.row_bytes
                v = (
                    torch.empty((0, *f.row_shape), dtype=f.dtype, device=device)
                    if num_rows == 0
                    else backing[off : off + field_bytes].view(f.dtype).view(num_rows, *f.row_shape)
                )
                views[f.name] = v
                slab, unpad, pad_vram_bytes = _make_field_slab(device, v, num_rows, f.row_bytes)
                slabs.append(slab)
                if unpad is not None:
                    unpads.append(unpad)
                    extra_owned.append(slab)
                    extra_vram_bytes += pad_vram_bytes
            shared_dev: Mapping[str, torch.Tensor] = (
                entry.shared_dev if entry.shared_dev is not None else MappingProxyType({})
            )
            views.update(shared_dev)
            wrapped = q.weight_type.from_storage(views, q.metadata)
            if device.type == "meta":
                owned_tensors: tuple[torch.Tensor, ...] = (backing, *extra_owned)
                vram_bytes = 0
            else:
                base_owned, base_vram_bytes = _quantized_buffer_owned_storage(wrapped, backing, shared_dev)
                owned_tensors = (*base_owned, *extra_owned)
                vram_bytes = base_vram_bytes + extra_vram_bytes
            return TableBuffer(
                layout_key=entry.layout_key,
                num_rows=num_rows,
                backing=backing,
                wrapped=wrapped,
                owned_gpu_tensors=owned_tensors,
                slab_tensors=tuple(slabs),
                unpad_copies=tuple(unpads),
                vram_bytes=vram_bytes,
                ready_event=ready_ev,
                reader_event=reader_ev,
            )

        buf = torch.empty((num_rows, *entry.row_shape), dtype=entry.dtype, device=device)
        slab, unpad, pad_vram_bytes = _make_field_slab(device, buf, num_rows, entry.row_bytes)
        vram_bytes = 0 if device.type == "meta" else int(buf.nbytes) + pad_vram_bytes
        owned = (buf, slab) if unpad is not None else (buf,)
        return TableBuffer(
            layout_key=entry.layout_key,
            num_rows=num_rows,
            backing=buf,
            wrapped=buf,
            owned_gpu_tensors=owned,
            slab_tensors=(slab,),
            unpad_copies=() if unpad is None else (unpad,),
            vram_bytes=vram_bytes,
            ready_event=ready_ev,
            reader_event=reader_ev,
        )


def prepare_ids_for_mailbox(
    device: torch.device,
    streams: StreamPair,
    ids: torch.Tensor,
    total_rows: int,
    *,
    capturing: bool,
) -> tuple[torch.cuda.Stream | None, torch.Tensor]:
    """Prepare flat `int32` IDs (validating eager CPU bounds; mapping GPU OOB to sentinel)."""
    with torch.inference_mode(False), device_ctx(device):
        comp_obj = torch.cuda.current_stream(device) if device.type == "cuda" else None
        flat = ids.detach().reshape(-1)
        if flat.is_neg():
            flat = flat.resolve_neg()
        if not capturing and flat.device.type == "cpu" and flat.numel() > 0:
            lo = int(flat.min().item())
            hi = int(flat.max().item())
            if lo < 0 or hi >= total_rows:
                bad = lo if lo < 0 else hi
                raise ValueError(f"row index {bad} out of bounds for {total_rows} rows")
        target_dtype = flat.dtype if flat.dtype is torch.int64 else torch.int32
        if flat.device != device or flat.dtype != target_dtype:
            flat = flat.to(
                device=device,
                dtype=target_dtype,
                non_blocking=(device.type == "cuda"),
            )
        oob_mask = (flat < 0) | (flat >= total_rows)
        ids_i32 = torch.where(oob_mask, total_rows, flat.to(torch.int32)).contiguous()
        streams.fork_copy_from_compute()
        return comp_obj, ids_i32


def launch_table_stage(
    device: torch.device,
    mb: MailboxHandle,
    streams: StreamPair,
    buf: TableBuffer,
    ids_i32: torch.Tensor,
    num_rows: int,
    tag: int,
    *,
    capturing: bool,
    wait_reader: bool,
) -> None:
    copy_obj = streams.copy
    keep_alive = (*buf.owned_gpu_tensors, buf.wrapped) if capturing else ()

    with torch.inference_mode(False), device_ctx(device):
        if copy_obj is not None and wait_reader and buf.reader_event is not None:
            copy_obj.wait_event(buf.reader_event)
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_obj) if copy_obj is not None else contextlib.nullcontext()
        )
        with stream_ctx:
            mb.fetch_slabs(buf.slab_tensors, ids_i32, num_rows, tag, keep_alive=keep_alive)
            for dst_u8, pad_u8, raw_rb in buf.unpad_copies:
                dst_u8.copy_(pad_u8[:, :raw_rb])
        if copy_obj is not None:
            if not capturing:
                ids_i32.record_stream(copy_obj)
                for t in buf.owned_gpu_tensors:
                    t.record_stream(copy_obj)
            if buf.ready_event is not None:
                buf.ready_event.record(copy_obj)


def yield_staged_buffer(
    device: torch.device,
    entry: TableEntry,
    buf: TableBuffer,
    ids_shape: tuple[int, ...],
    comp_obj: torch.cuda.Stream | None,
    used_in_scope: set[int],
    *,
    capturing: bool,
    copy_dense_output: bool,
) -> Iterator[torch.Tensor]:
    def _finish_reader() -> None:
        suppress = sys.exc_info()[0] is not None
        recorded = False
        with device_ctx(device):
            if comp_obj is not None:
                cm = contextlib.suppress(BaseException) if suppress else contextlib.nullcontext()
                with cm:
                    if not capturing:
                        for tensor in buf.owned_gpu_tensors:
                            tensor.record_stream(comp_obj)
                    if buf.reader_event is not None:
                        buf.reader_event.record(comp_obj)
                        recorded = True
        if not capturing and recorded:
            buf.has_reader = True
        used_in_scope.add(id(buf))

    with device_ctx(device):
        if comp_obj is not None and buf.ready_event is not None:
            comp_obj.wait_event(buf.ready_event)
        if entry.quant is not None or copy_dense_output:
            try:
                base = buf.wrapped.dequantize() if entry.quant is not None else buf.wrapped
                out = base.reshape((*ids_shape, *entry.row_shape))
                if entry.quant is None:
                    out = out.clone()
            finally:
                _finish_reader()
            yield out
            return
        out = buf.wrapped.reshape((*ids_shape, *entry.row_shape))
    try:
        yield out
    finally:
        _finish_reader()


def cleanup_pending_staged(
    device: torch.device,
    staged_by_pos: Mapping[int, TableBuffer],
    comp_obj: torch.cuda.Stream | None,
    *,
    exc_active: bool,
) -> None:
    cm = contextlib.suppress(BaseException) if exc_active else contextlib.nullcontext()
    with device_ctx(device):
        for pending_buf in staged_by_pos.values():
            if comp_obj is not None and pending_buf.ready_event is not None:
                with cm:
                    comp_obj.wait_event(pending_buf.ready_event)
