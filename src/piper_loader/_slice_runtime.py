"""Internal offload runtime construction, decode prefetch, and wave streaming for `SliceLoader`."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.cache import (
    ExchangePlan,
    PendingExchange,
    SlotDirectory,
    cache_build_wave_map_,
    cache_exchange_slabs_,
    cache_plan_fetch_,
    cache_plan_waves_,
)

from ._packing import enter_prefetch_scope, with_error_suppressed
from ._slice_layout import SliceBudgetConfig, SliceModuleSpan
from ._staging import (
    EntryGuard,
    MailboxHandle,
    compute_mailbox_max_entries,
    enter_device_context,
    get_current_stream_handle,
)
from .host_store import HostStore

_DEFAULT_MAX_PROMOTE = 2
_DEFAULT_HYSTERESIS = 1.05

SlicePass = tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]


@dataclass(frozen=True)
class WaveStreams:
    copy_stream: torch.cuda.Stream
    plan_ready: torch.cuda.Event
    control_d2h: torch.cuda.Event
    copy_join: torch.cuda.Event
    eager_done: torch.cuda.Event
    wave_ready: tuple[torch.cuda.Event, torch.cuda.Event]
    wave_done: tuple[torch.cuda.Event, torch.cuda.Event]

    @classmethod
    def create(cls, device: torch.device) -> WaveStreams:
        def _create_event() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=False)

        with torch.cuda.device(device):
            return cls(
                torch.cuda.Stream(device=device),
                _create_event(),
                _create_event(),
                _create_event(),
                _create_event(),
                (_create_event(), _create_event()),
                (_create_event(), _create_event()),
            )


@dataclass(frozen=True)
class SliceStorageIds:
    fixed_entry_ids: Sequence[int]
    payload_entry_ids: Sequence[Sequence[int]]
    slice_payload_bytes: Sequence[tuple[int, ...]]


@dataclass(frozen=True)
class OffloadRuntime:
    device: torch.device
    device_slabs: tuple[torch.Tensor, ...]
    slot_offsets: tuple[torch.Tensor | None, ...]
    directory: SlotDirectory
    tier_num_resident: tuple[int, ...]
    slice_bytes_gpu: tuple[torch.Tensor | None, ...]
    slab_transfer_bytes: tuple[int, ...]
    fetch_slices_gpu: torch.Tensor
    destination_slots_gpu: torch.Tensor
    num_operations_gpu: torch.Tensor
    num_operations_host: torch.Tensor
    wave_maps: tuple[torch.Tensor, torch.Tensor]
    mailbox: MailboxHandle
    tag: int

    def drain(self) -> None:
        self.mailbox.drain()

    def close(self) -> None:
        self.mailbox.close()

    def stage_slices(
        self,
        plan: ExchangePlan,
        range_start: int,
        range_end: int,
        destination_slot_base: int,
        *,
        is_async: bool = False,
    ) -> PendingExchange | None:
        if range_start >= range_end:
            return None
        self.mailbox.validate_status()
        if self.mailbox.mailbox is None:
            return None
        return cache_exchange_slabs_(
            self.device_slabs,
            self.mailbox.mailbox,
            plan=plan,
            slot_offsets=self.slot_offsets,
            slot_bytes=self.slab_transfer_bytes,
            item_bytes=self.slice_bytes_gpu,
            slot_start=0 if plan.dst_slots is not None else destination_slot_base,
            slice_start=range_start,
            slice_len=range_end - range_start,
            tag=self.tag,
            non_blocking=is_async,
        )

    def plan_decode(
        self,
        span: SliceModuleSpan,
        ids: torch.Tensor,
        *,
        promote: bool,
        decay: float,
    ) -> tuple[ExchangePlan, int]:
        self.mailbox.validate_status()
        plan = cache_plan_fetch_(
            ids,
            self.directory,
            item_offset=span.slice_offset,
            item_count=span.num_slices,
            promote=promote,
            max_promote=_DEFAULT_MAX_PROMOTE,
            decay=decay,
            hysteresis=_DEFAULT_HYSTERESIS,
            out_fetch_items=self.fetch_slices_gpu,
            out_dst_slots=self.destination_slots_gpu,
            out_num_ops=self.num_operations_gpu,
        )
        assert plan.slot_ids is not None
        return plan, min(int(ids.numel()), span.num_offloadable)

    def _start_decode_prefetch(
        self,
        plan: ExchangePlan,
        max_misses: int,
        *,
        entering_stream: torch.cuda.Stream | None,
        streams: WaveStreams | None,
        use_copy_stream: bool,
    ) -> Callable[[], object] | None:
        if max_misses <= 0:
            return None
        if use_copy_stream and streams is not None and entering_stream is not None:
            copy_stream = streams.copy_stream
            with enter_device_context(self.device):
                streams.plan_ready.record(entering_stream)
                copy_stream.wait_event(streams.plan_ready)
                try:
                    with torch.cuda.stream(copy_stream):
                        self.stage_slices(plan, 0, max_misses, 0)
                        streams.wave_ready[0].record(copy_stream)
                except BaseException:
                    with contextlib.suppress(BaseException):
                        streams.copy_join.record(copy_stream)
                        entering_stream.wait_event(streams.copy_join)
                    raise
            return lambda: entering_stream.wait_event(streams.wave_ready[0])
        if max_misses <= self.mailbox.max_entries:
            pending = self.stage_slices(plan, 0, max_misses, 0, is_async=True)
            return None if pending is None else pending.complete_
        return lambda: self.stage_slices(plan, 0, max_misses, 0)

    @contextlib.contextmanager
    def run_offloaded_prefetch(
        self,
        store: HostStore,
        streams: WaveStreams | None,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        max_active: int,
        promote: bool,
        decay: float,
        capturing: bool,
        entering_stream: torch.cuda.Stream | None,
    ) -> Generator[Callable[[], Iterator[SlicePass]]]:
        decode_slot_ids: torch.Tensor | None = None
        pending_complete: Callable[[], object] | None = None
        active_wave_generator: Generator[SlicePass] | None = None
        if ids.numel() <= max_active:
            plan, max_misses = self.plan_decode(span, ids, promote=promote, decay=decay)
            assert plan.slot_ids is not None
            decode_slot_ids = plan.slot_ids
            use_copy_stream = store.runtime.backend == "cuda" and streams is not None
            pending_complete = self._start_decode_prefetch(
                plan,
                max_misses,
                entering_stream=entering_stream,
                streams=streams,
                use_copy_stream=use_copy_stream,
            )

        def _complete_pending(*, switch_stream: bool, exception_active: bool) -> None:
            nonlocal pending_complete
            complete, pending_complete = pending_complete, None
            if complete is None:
                return
            stream_context = (
                torch.cuda.stream(entering_stream)
                if switch_stream and entering_stream is not None
                else contextlib.nullcontext()
            )
            with (
                torch.inference_mode(False),
                enter_device_context(self.device),
                with_error_suppressed(exception_active),
                stream_context,
            ):
                complete()

        def _resolve() -> Iterator[SlicePass]:
            nonlocal active_wave_generator
            if (
                entering_stream is not None
                and get_current_stream_handle(self.device) != int(entering_stream.cuda_stream)
            ):
                raise RuntimeError(
                    "prefetch_slices() take_slices() must stay on the same CUDA/HIP stream that entered it."
                )
            if decode_slot_ids is not None:
                _complete_pending(switch_stream=False, exception_active=False)
                return iter(((views, decode_slot_ids, None, False),))
            active_wave_generator = self.stream_waves(
                streams, span, views, ids, decay=decay, capturing=capturing
            )
            return active_wave_generator

        def _finalize(exception_active: bool) -> None:
            if pending_complete is not None:
                _complete_pending(switch_stream=True, exception_active=exception_active)
            elif active_wave_generator is not None:
                stream_context = (
                    torch.cuda.stream(entering_stream)
                    if entering_stream is not None
                    else contextlib.nullcontext()
                )
                with (
                    enter_device_context(self.device),
                    with_error_suppressed(exception_active),
                    stream_context,
                ):
                    active_wave_generator.close()

        with enter_prefetch_scope(
            _resolve, label="prefetch_slices()", take_label="take_slices()", on_finish=_finalize
        ) as take:
            yield take

    def _stage_wave(
        self,
        plan: ExchangePlan,
        wave: int,
        wave_buffer_index: int,
        *,
        wave_slots: int,
        max_misses: int,
        double_buffer: bool,
    ) -> None:
        cache_build_wave_map_(
            plan,
            self.directory,
            wave,
            out=self.wave_maps[wave_buffer_index],
            double_buffer=double_buffer,
        )
        wave_start = wave * wave_slots
        self.stage_slices(
            plan,
            wave_start,
            min(wave_start + wave_slots, max_misses),
            self.directory.num_resident + (wave_buffer_index * wave_slots if double_buffer else 0),
        )

    def _resolve_num_waves(
        self,
        streams: WaveStreams | None,
        *,
        capturing: bool,
        max_waves: int,
        wave_slots: int,
    ) -> int:
        if capturing or self.device.type == "meta":
            return max_waves
        if streams is not None:
            streams.control_d2h.synchronize()
        actual = int(self.num_operations_host[0].item())
        return 0 if actual <= 0 else min(max_waves, (actual + wave_slots - 1) // wave_slots)

    def _stream_waves_single(
        self,
        streams: WaveStreams | None,
        plan: ExchangePlan,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        capturing: bool,
        wave_slots: int,
        max_misses: int,
    ) -> Generator[SlicePass]:
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        if not capturing and self.device.type == "cuda":
            with torch.inference_mode(False):
                self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
            if streams is not None:
                streams.control_d2h.record(torch.cuda.current_stream(self.device))
        yield views, ids, self.directory.item_to_slot[start:end], False
        num_waves = self._resolve_num_waves(
            streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
        )
        for wave in range(num_waves):
            self._stage_wave(
                plan, wave, 0, wave_slots=wave_slots, max_misses=max_misses, double_buffer=False
            )
            yield views, ids, self.wave_maps[0][start:end], True

    def _stream_waves_double(
        self,
        streams: WaveStreams,
        plan: ExchangePlan,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        capturing: bool,
        wave_slots: int,
        max_misses: int,
    ) -> Generator[SlicePass]:
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        compute_stream, copy_stream = torch.cuda.current_stream(self.device), streams.copy_stream
        streams.plan_ready.record(compute_stream)
        copy_stream.wait_event(streams.plan_ready)
        exception_active = False
        try:
            with torch.cuda.stream(copy_stream):
                if not capturing:
                    with torch.inference_mode(False):
                        self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
                    streams.control_d2h.record(copy_stream)
                self._stage_wave(
                    plan, 0, 0, wave_slots=wave_slots, max_misses=max_misses, double_buffer=True
                )
                streams.wave_ready[0].record(copy_stream)

            yield views, ids, self.directory.item_to_slot[start:end], False
            num_waves = self._resolve_num_waves(
                streams, capturing=capturing, max_waves=max_waves, wave_slots=wave_slots
            )
            for wave in range(num_waves):
                wave_buffer_index = wave & 1
                compute_stream.wait_event(streams.wave_ready[wave_buffer_index])
                if wave + 1 < num_waves:
                    next_index = (wave + 1) & 1
                    if wave >= 1:
                        copy_stream.wait_event(streams.wave_done[next_index])
                    with torch.cuda.stream(copy_stream):
                        self._stage_wave(
                            plan,
                            wave + 1,
                            next_index,
                            wave_slots=wave_slots,
                            max_misses=max_misses,
                            double_buffer=True,
                        )
                        streams.wave_ready[next_index].record(copy_stream)
                yield views, ids, self.wave_maps[wave_buffer_index][start:end], True
                streams.wave_done[wave_buffer_index].record(compute_stream)
        except BaseException:
            exception_active = True
            raise
        finally:
            with enter_device_context(self.device), with_error_suppressed(exception_active):
                streams.copy_join.record(copy_stream)
                compute_stream.wait_event(streams.copy_join)

    def stream_waves(
        self,
        streams: WaveStreams | None,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        decay: float,
        capturing: bool,
    ) -> Generator[SlicePass]:
        self.mailbox.validate_status()
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        plan = cache_plan_waves_(
            ids,
            self.directory,
            item_offset=start,
            item_count=span.num_slices,
            update_stats=True,
            decay=decay,
            out_fetch_items=self.fetch_slices_gpu,
            out_num_ops=self.num_operations_gpu,
        )
        max_misses = min(int(ids.numel()), span.num_offloadable)
        if max_misses == 0:
            yield views, ids, self.directory.item_to_slot[start:end], False
            return

        num_scratch = self.directory.num_scratch
        use_double_buffer = streams is not None and num_scratch >= 2 and num_scratch % 2 == 0
        wave_slots = num_scratch // 2 if use_double_buffer else num_scratch
        if not use_double_buffer or streams is None:
            yield from self._stream_waves_single(
                streams,
                plan,
                span,
                views,
                ids,
                capturing=capturing,
                wave_slots=wave_slots,
                max_misses=max_misses,
            )
            return
        yield from self._stream_waves_double(
            streams,
            plan,
            span,
            views,
            ids,
            capturing=capturing,
            wave_slots=wave_slots,
            max_misses=max_misses,
        )


@dataclass(frozen=True)
class LoadedSliceState:
    device_slabs: tuple[torch.Tensor, ...]  # (device_fixed, *device_payloads)
    device_offsets: tuple[torch.Tensor, ...]
    device_offsets_host: tuple[tuple[int, ...], ...]
    views: Mapping[str, torch.Tensor]
    offload: OffloadRuntime | None
    vram_bytes: int


def open_offload_runtime(
    store: HostStore,
    device: torch.device,
    guard: EntryGuard,
    config: SliceBudgetConfig,
    storage_ids: SliceStorageIds,
    tier_num_resident: tuple[int, ...],
    scratch_strides: tuple[int, ...],
    directory: SlotDirectory,
    device_slabs: tuple[torch.Tensor, ...],
    device_offsets: Sequence[torch.Tensor],
) -> OffloadRuntime:
    num_tables = config.layout.num_offset_tables
    offloaded_tiers = [
        tier
        for tier, num_resident in zip(config.tiers, tier_num_resident, strict=True)
        if not tier.always_resident and num_resident < tier.num_slices
    ]
    offloaded_slices = {slice_id for tier in offloaded_tiers for slice_id in tier.slice_ids}
    slab_transfer_bytes = (config.layout.record_stride_bytes, *scratch_strides)
    pin_host = device.type == "cuda"
    host_device = "meta" if device.type == "meta" else "cpu"

    with torch.inference_mode(False):
        slice_bytes_gpu: tuple[torch.Tensor | None, ...] = (
            None,
            *(
                torch.tensor(
                    [
                        storage_ids.slice_payload_bytes[slice_id][table_index]
                        if slice_id in offloaded_slices
                        else 0
                        for slice_id in range(config.num_slices)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                for table_index in range(num_tables)
            ),
        )
        fetch_gpu = torch.empty((config.max_control_slices,), dtype=torch.int32, device=device)
        destination_gpu = torch.empty((config.max_control_slices,), dtype=torch.int32, device=device)
        num_operations_gpu = torch.empty((1,), dtype=torch.int32, device=device)
        wave_maps = (
            torch.empty((config.num_slices,), dtype=torch.int32, device=device),
            torch.empty((config.num_slices,), dtype=torch.int32, device=device),
        )
        num_operations_host = torch.zeros(
            (1,), dtype=torch.int32, device=host_device, pin_memory=pin_host
        )

    num_slabs = len(slab_transfer_bytes)
    mailbox = MailboxHandle(
        store,
        device,
        num_slots=2,
        max_entries=compute_mailbox_max_entries(config.max_active),
        max_slabs=num_slabs,
        max_slab_bytes=slab_transfer_bytes,
        max_bounce_entries=min(config.max_active, compute_mailbox_max_entries(config.max_active)),
        enable_evict=False,
        guard=guard,
    )
    try:
        tag = 0
        first_offloaded = next(tier.slice_ids[0] for tier in offloaded_tiers if tier.slice_ids)
        all_entry_ids = [
            list(storage_ids.fixed_entry_ids),
            *(
                [
                    storage_ids.payload_entry_ids[
                        slice_id if slice_id in offloaded_slices else first_offloaded
                    ][table_index]
                    for slice_id in range(config.num_slices)
                ]
                for table_index in range(num_tables)
            ),
        ]
        keep_alive: list[object] = [
            guard,
            num_operations_host,
            *device_slabs,
            *device_offsets,
            *(tensor for tensor in slice_bytes_gpu if tensor is not None),
            fetch_gpu,
            destination_gpu,
            num_operations_gpu,
            *wave_maps,
            *directory.directory_tensors(),
        ]
        if directory.item_tier is not None:
            keep_alive.append(directory.item_tier)
        if mailbox.stager is not None:
            tag = mailbox.stager.register_indexed_entries(
                all_entry_ids, list(slab_transfer_bytes), keep_alive
            )
    except BaseException:
        with contextlib.suppress(BaseException):
            mailbox.close()
        raise

    return OffloadRuntime(
        device=device,
        device_slabs=device_slabs,
        slot_offsets=(None, *device_offsets),
        directory=directory,
        tier_num_resident=tier_num_resident,
        slice_bytes_gpu=slice_bytes_gpu,
        slab_transfer_bytes=slab_transfer_bytes,
        fetch_slices_gpu=fetch_gpu,
        destination_slots_gpu=destination_gpu,
        num_operations_gpu=num_operations_gpu,
        num_operations_host=num_operations_host,
        wave_maps=wave_maps,
        mailbox=mailbox,
        tag=tag,
    )
