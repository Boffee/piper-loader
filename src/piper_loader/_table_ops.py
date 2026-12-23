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
from ._packing import ParameterTarget, align_up, compute_packed_field_offsets
from ._quantized import RegisteredQuantized
from ._staging import MailboxHandle, StreamPair, enter_device_context
from .checkpoint import FileTensor, QuantizedWeightSpec, _read_limited_cpu_slot
from .host_store import copy_tensor_bytes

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
    io_operations: int
    deduplicated_rows: int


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
    targets: tuple[ParameterTarget, ...]
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    logical_shape: tuple[int, ...]
    row_shape: tuple[int, ...]
    dtype: torch.dtype
    row_bytes: int
    full_vram_bytes: int
    shared_vram_bytes: int
    layout_key: tuple[object, ...]
    source: FileTensor | QuantizedWeightSpec
    quantized: _QuantizedTableLayout | None
    resident_entry_id: int | None = None
    resident_registered: RegisteredQuantized | None = None
    resident_tensor: torch.Tensor | None = None
    shared_device: Mapping[str, torch.Tensor] | None = None

    @property
    def field_row_bytes(self) -> list[int]:
        return (
            [field.row_bytes for field in self.quantized.fields]
            if self.quantized is not None
            else [self.row_bytes]
        )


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
        if (
            flat.nbytes > 0
            and flat.storage_offset() * 8 + flat.nbytes > flat.untyped_storage().nbytes()
        ):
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
) -> tuple[
    list[_QuantizedFieldLayout],
    list[_core.FileTensor],
    dict[str, torch.Tensor],
    dict[str, object],
]:
    if spec.needs_transcode:
        raise ValueError(
            f"QuantizedWeightSpec specifies active_type={spec.resolved_active_type.__name__} != "
            f"weight_type={spec.weight_type.__name__}; offload_tables wraps weights zero-copy."
        )
    if spec.ndim < 1 or spec.shape[0] <= 0:
        raise ValueError(
            f"QuantizedWeightSpec tables must have ndim >= 1 and >= 1 row; got shape {spec.shape}."
        )
    num_rows = int(spec.shape[0])
    shell = spec.to_meta()
    cpu_slots = spec._validate_cpu_slots()
    plan0 = shell.row_slice_plan(0, 1, cpu_slots=cpu_slots or None)
    plan1 = shell.row_slice_plan(1, 2, cpu_slots=cpu_slots or None) if num_rows >= 2 else None
    if plan1 is not None and (
        plan1.slots.keys() != plan0.slots.keys() or dict(plan1.metadata) != dict(plan0.metadata)
    ):
        raise ValueError(
            "offload_tables only supports fixed-row QuantizedWeightSpec with uniform metadata."
        )

    fields: list[_QuantizedFieldLayout] = []
    raw_fields: list[_core.FileTensor] = []
    shared: dict[str, torch.Tensor] = {}
    for slot_name, span0 in plan0.slots.items():
        if slot_name not in spec.storage:
            raise RuntimeError(
                f"{spec.weight_type.__name__} row_slice_plan referenced unknown slot {slot_name!r}."
            )
        source = spec.storage[slot_name]
        if span0 is None:
            if plan1 is not None and plan1.slots.get(slot_name) is not None:
                raise ValueError(
                    f"QuantizedWeightSpec slot {slot_name!r} has non-uniform shared slice plan."
                )
            shared[slot_name] = _read_limited_cpu_slot(source, slot_name)
            continue
        if (
            not isinstance(span0, SlotSpan)
            or span0.offset != 0
            or not span0.shape
            or span0.shape[0] != 1
        ):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} is not fixed-row)."
            )
        slot_row_shape = tuple(int(dim) for dim in span0.shape[1:])
        slot_row_elements = math.prod(slot_row_shape)
        if plan1 is not None and plan1.slots.get(slot_name) != SlotSpan(
            slot_row_elements, span0.shape
        ):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} has variable stride)."
            )
        if not isinstance(source, FileTensor):
            raise ValueError(
                f"offload_tables requires disk-backed FileTensor for per-row slot {slot_name!r}; "
                f"got {type(source).__name__}."
            )
        if tuple(source.shape) != (num_rows, *slot_row_shape):
            raise ValueError(
                f"offload_tables only supports fixed-row QuantizedWeightSpec (slot {slot_name!r} shape "
                f"{tuple(source.shape)} != expected {(num_rows, *slot_row_shape)})."
            )
        fields.append(
            _QuantizedFieldLayout(
                name=slot_name,
                dtype=source.dtype,
                row_shape=slot_row_shape,
                row_bytes=slot_row_elements * source.dtype.itemsize,
            )
        )
        raw_fields.append(source._raw)
    if not fields:
        raise ValueError("QuantizedWeightSpec must have at least one per-row storage slot.")
    return fields, raw_fields, shared, dict(plan0.metadata)


def _collect_quantized_buffer_owned_storage(
    wrapper: QuantizedWeight,
    backing: torch.Tensor,
    shared_device: Mapping[str, torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Collect unique device tensors owned by a staging wrapper (excluding `shared_device`) and sum bytes."""
    shared_pointers = {int(tensor.untyped_storage().data_ptr()) for tensor in shared_device.values()}
    seen: set[int] = {int(backing.untyped_storage().data_ptr())}
    owned: list[torch.Tensor] = [backing]
    total = int(backing.untyped_storage().nbytes())
    names, _ = wrapper.__tensor_flatten__()
    for name in names:
        tensor = getattr(wrapper, name, None)
        if isinstance(tensor, torch.Tensor) and tensor.device.type != "meta":
            storage = tensor.untyped_storage()
            pointer = int(storage.data_ptr())
            if pointer not in shared_pointers and pointer not in seen:
                seen.add(pointer)
                owned.append(tensor)
                total += int(storage.nbytes())
    return tuple(owned), total


def evaluate_resident_weight(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate a resident table weight (plain `Tensor` or `QuantizedWeight`) for any-rank `ids`."""
    if isinstance(weight, QuantizedWeight):
        indices = ids if ids.device == weight.device else ids.to(device=weight.device)
        if indices.dtype not in (torch.int32, torch.int64):
            indices = indices.to(torch.int64)
        return F.embedding(indices, weight)
    output_shape = (*ids.shape, *weight.shape[1:])
    if ids.numel() == 0 or weight.device.type == "meta":
        return torch.empty(output_shape, dtype=weight.dtype, device=weight.device)
    flat = ids.reshape(-1)
    if flat.device != weight.device:
        flat = flat.to(device=weight.device)
    if flat.dtype is not torch.int64:
        flat = flat.to(torch.int64)
    return weight.index_select(0, flat).reshape(output_shape)


def evaluate_standalone_table_module(module: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate an unbound resident table module when `loader is None` or outside `offload_tables`."""
    if isinstance(module, nn.Embedding):
        return evaluate_resident_weight(module.weight, ids)
    tensors = [
        tensor
        for _, tensor in (
            *module.named_parameters(recurse=False, remove_duplicate=False),
            *module.named_buffers(recurse=False, remove_duplicate=False),
        )
    ]
    if len(tensors) != 1:
        raise ValueError(
            f"Table module {type(module).__name__} must have exactly 1 weight tensor; "
            f"found {len(tensors)}."
        )
    return evaluate_resident_weight(tensors[0], ids)


def _build_shared_layout_signature(shared_cpu: Mapping[str, torch.Tensor]) -> tuple[object, ...]:
    return tuple(
        (key, str(value.dtype), tuple(value.shape), copy_tensor_bytes(value))
        for key, value in sorted(shared_cpu.items())
    )


def build_table_entry(
    table_id: int,
    module: nn.Module,
    full_name: str,
    targets: tuple[ParameterTarget, ...],
    placeholder: torch.Tensor,
    source: FileTensor | QuantizedWeightSpec,
) -> tuple[TableEntry, list[_core.FileTensor]]:
    if isinstance(source, QuantizedWeightSpec):
        quantized_fields, quantized_raw_fields, shared_cpu, row_metadata = _inspect_quantized_table(
            source
        )
        with torch.inference_mode(False):
            shared_clean = {
                key: value.detach().to(device="cpu", copy=True)
                for key, value in shared_cpu.items()
            }
        shared_bytes = sum(int(value.nbytes) for value in shared_clean.values())
        quantized_layout: _QuantizedTableLayout | None = _QuantizedTableLayout(
            weight_type=source.weight_type,
            metadata=MappingProxyType(row_metadata),
            fields=tuple(quantized_fields),
            shared_cpu=MappingProxyType(shared_clean),
            shared_bytes=shared_bytes,
        )
        row_bytes = sum(field.row_bytes for field in quantized_fields)
        logical_shape = tuple(int(dim) for dim in source.shape)
        full_vram_bytes = sum(
            slot.dtype.itemsize * math.prod(int(dim) for dim in slot.shape)
            for slot in source.storage.values()
        )
        layout_key: tuple[object, ...] = (
            "quantized",
            source.weight_type,
            tuple((field.name, str(field.dtype), field.row_shape) for field in quantized_fields),
            tuple(sorted((key, repr(value)) for key, value in row_metadata.items())),
            _build_shared_layout_signature(shared_clean),
        )
        raw_fields = quantized_raw_fields
        dtype = source.dtype
    else:
        if source.ndim < 1:
            raise ValueError(f"offload_tables tensor {full_name!r} must have ndim >= 1.")
        quantized_layout = None
        shared_bytes = 0
        logical_shape = tuple(int(dim) for dim in source.shape)
        row_bytes = math.prod(logical_shape[1:]) * source.dtype.itemsize
        full_vram_bytes = int(source.nbytes)
        layout_key = ("dense", logical_shape[1:], str(source.dtype))
        raw_fields = [source._raw]
        dtype = source.dtype

    if logical_shape[0] > _INT32_MAX:
        raise ValueError(
            f"offload_tables table {full_name!r} has {logical_shape[0]} rows, "
            f"exceeding the supported maximum of {_INT32_MAX} rows."
        )

    entry = TableEntry(
        table_id=table_id,
        module=module,
        targets=targets,
        placeholder_shape=tuple(int(dim) for dim in placeholder.shape),
        placeholder_dtype=placeholder.dtype,
        logical_shape=logical_shape,
        row_shape=logical_shape[1:],
        dtype=dtype,
        row_bytes=row_bytes,
        full_vram_bytes=full_vram_bytes,
        shared_vram_bytes=shared_bytes,
        layout_key=layout_key,
        source=source,
        quantized=quantized_layout,
    )
    return entry, raw_fields


def _build_field_slab(
    device: torch.device, field_view: torch.Tensor, num_rows: int, row_bytes: int
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int] | None, int]:
    if num_rows == 0:
        return (
            torch.empty((0, align_up(row_bytes, 4)), dtype=torch.uint8, device=device),
            None,
            0,
        )
    raw_bytes = field_view.reshape(num_rows, -1).view(torch.uint8)
    if row_bytes % 4 == 0:
        return raw_bytes, None, 0
    padded_width = align_up(row_bytes, 16)
    padded = torch.empty((num_rows, padded_width), dtype=torch.uint8, device=device)
    extra_vram_bytes = 0 if device.type == "meta" else int(padded.nbytes)
    return padded, (raw_bytes, padded, row_bytes), extra_vram_bytes


def allocate_table_buffer(device: torch.device, entry: TableEntry, num_rows: int) -> TableBuffer:
    with torch.inference_mode(False), enter_device_context(device):
        ready_event = torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        reader_event = torch.cuda.Event(enable_timing=False) if device.type == "cuda" else None
        quantized = entry.quantized
        if quantized is not None:
            offsets, total_packed = compute_packed_field_offsets(
                [field.row_bytes for field in quantized.fields], num_rows
            )
            backing = torch.empty((total_packed,), dtype=torch.uint8, device=device)
            views: dict[str, torch.Tensor] = {}
            slabs: list[torch.Tensor] = []
            unpads: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            extra_owned: list[torch.Tensor] = []
            extra_vram_bytes = 0
            for field, offset in zip(quantized.fields, offsets, strict=True):
                field_bytes = num_rows * field.row_bytes
                view = (
                    torch.empty((0, *field.row_shape), dtype=field.dtype, device=device)
                    if num_rows == 0
                    else backing[offset : offset + field_bytes]
                    .view(field.dtype)
                    .view(num_rows, *field.row_shape)
                )
                views[field.name] = view
                slab, unpad, pad_vram_bytes = _build_field_slab(
                    device, view, num_rows, field.row_bytes
                )
                slabs.append(slab)
                if unpad is not None:
                    unpads.append(unpad)
                    extra_owned.append(slab)
                    extra_vram_bytes += pad_vram_bytes
            shared_device: Mapping[str, torch.Tensor] = (
                entry.shared_device if entry.shared_device is not None else MappingProxyType({})
            )
            views.update(shared_device)
            wrapped = quantized.weight_type.from_storage(views, quantized.metadata)
            if device.type == "meta":
                owned_tensors: tuple[torch.Tensor, ...] = (backing, *extra_owned)
                vram_bytes = 0
            else:
                base_owned, base_vram_bytes = _collect_quantized_buffer_owned_storage(
                    wrapped, backing, shared_device
                )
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
                ready_event=ready_event,
                reader_event=reader_event,
            )

        buffer = torch.empty((num_rows, *entry.row_shape), dtype=entry.dtype, device=device)
        slab, unpad, pad_vram_bytes = _build_field_slab(device, buffer, num_rows, entry.row_bytes)
        vram_bytes = 0 if device.type == "meta" else int(buffer.nbytes) + pad_vram_bytes
        owned = (buffer, slab) if unpad is not None else (buffer,)
        return TableBuffer(
            layout_key=entry.layout_key,
            num_rows=num_rows,
            backing=buffer,
            wrapped=buffer,
            owned_gpu_tensors=owned,
            slab_tensors=(slab,),
            unpad_copies=() if unpad is None else (unpad,),
            vram_bytes=vram_bytes,
            ready_event=ready_event,
            reader_event=reader_event,
        )


def prepare_ids_for_mailbox(
    device: torch.device,
    streams: StreamPair,
    ids: torch.Tensor,
    total_rows: int,
    *,
    capturing: bool,
) -> tuple[torch.cuda.Stream | None, torch.Tensor]:
    """Prepare flat `int32` IDs (validating eager CPU bounds; mapping GPU out-of-range to sentinel)."""
    with torch.inference_mode(False), enter_device_context(device):
        compute_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        flat = ids.detach().reshape(-1)
        if flat.is_neg():
            flat = flat.resolve_neg()
        if not capturing and flat.device.type == "cpu" and flat.numel() > 0:
            low = int(flat.min().item())
            high = int(flat.max().item())
            if low < 0 or high >= total_rows:
                bad = low if low < 0 else high
                raise ValueError(f"row index {bad} out of bounds for {total_rows} rows")
        target_dtype = flat.dtype if flat.dtype is torch.int64 else torch.int32
        if flat.device != device or flat.dtype != target_dtype:
            flat = flat.to(
                device=device,
                dtype=target_dtype,
                non_blocking=(device.type == "cuda"),
            )
        out_of_range = (flat < 0) | (flat >= total_rows)
        ids_int32 = torch.where(out_of_range, total_rows, flat.to(torch.int32)).contiguous()
        streams.fork_copy_from_compute()
        return compute_stream, ids_int32


def stage_table_buffer(
    device: torch.device,
    mailbox: MailboxHandle,
    streams: StreamPair,
    buffer: TableBuffer,
    ids_int32: torch.Tensor,
    num_rows: int,
    tag: int,
    *,
    capturing: bool,
    wait_reader: bool,
) -> None:
    copy_stream = streams.copy
    keep_alive = (*buffer.owned_gpu_tensors, buffer.wrapped) if capturing else ()

    with torch.inference_mode(False), enter_device_context(device):
        if copy_stream is not None and wait_reader and buffer.reader_event is not None:
            copy_stream.wait_event(buffer.reader_event)
        stream_context: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_stream) if copy_stream is not None else contextlib.nullcontext()
        )
        with stream_context:
            mailbox.fetch_slabs(
                buffer.slab_tensors, ids_int32, num_rows, tag, keep_alive=keep_alive
            )
            for destination_raw, padded_raw, raw_row_bytes in buffer.unpad_copies:
                destination_raw.copy_(padded_raw[:, :raw_row_bytes])
        if copy_stream is not None:
            if not capturing:
                ids_int32.record_stream(copy_stream)
                for tensor in buffer.owned_gpu_tensors:
                    tensor.record_stream(copy_stream)
            if buffer.ready_event is not None:
                buffer.ready_event.record(copy_stream)


def yield_staged_buffer(
    device: torch.device,
    entry: TableEntry,
    buffer: TableBuffer,
    ids_shape: tuple[int, ...],
    compute_stream: torch.cuda.Stream | None,
    used_in_scope: set[int],
    *,
    capturing: bool,
    copy_dense_output: bool,
) -> Iterator[torch.Tensor]:
    def _finish_reader() -> None:
        suppress = sys.exc_info()[0] is not None
        recorded = False
        with enter_device_context(device):
            if compute_stream is not None:
                guard_context = (
                    contextlib.suppress(BaseException) if suppress else contextlib.nullcontext()
                )
                with guard_context:
                    if not capturing:
                        for tensor in buffer.owned_gpu_tensors:
                            tensor.record_stream(compute_stream)
                    if buffer.reader_event is not None:
                        buffer.reader_event.record(compute_stream)
                        recorded = True
        if not capturing and recorded:
            buffer.has_reader = True
        used_in_scope.add(id(buffer))

    with enter_device_context(device):
        if compute_stream is not None and buffer.ready_event is not None:
            compute_stream.wait_event(buffer.ready_event)
        if entry.quantized is not None or copy_dense_output:
            try:
                base = buffer.wrapped.dequantize() if entry.quantized is not None else buffer.wrapped
                output = base.reshape((*ids_shape, *entry.row_shape))
                if entry.quantized is None:
                    output = output.clone()
            finally:
                _finish_reader()
            yield output
            return
        output = buffer.wrapped.reshape((*ids_shape, *entry.row_shape))
    try:
        yield output
    finally:
        _finish_reader()


def clear_pending_staged(
    device: torch.device,
    staged_by_position: Mapping[int, TableBuffer],
    compute_stream: torch.cuda.Stream | None,
    *,
    exception_active: bool,
) -> None:
    guard_context = (
        contextlib.suppress(BaseException) if exception_active else contextlib.nullcontext()
    )
    with enter_device_context(device):
        for pending_buffer in staged_by_position.values():
            if compute_stream is not None and pending_buffer.ready_event is not None:
                with guard_context:
                    compute_stream.wait_event(pending_buffer.ready_event)
