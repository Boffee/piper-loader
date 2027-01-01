"""Internal offload runtime construction, decode prefetch, and wave streaming for `SliceLoader`."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.cache import (
    ExchangePlan,
    SlotDirectory,
    cache_build_wave_map_,
    cache_plan_fetch_,
    cache_plan_waves_,
)

from ._packing import enter_prefetch_scope, with_error_suppressed
from ._slice_layout import SliceBudgetConfig, SliceModuleSpan
from ._staging import (
    EntryGuard,
    MailboxHandle,
    MailboxPipeline,
    SlabLayout,
    compute_mailbox_max_entries,
    enter_device_context,
    get_current_stream_handle,
)
from .host_store import HostStore

_DEFAULT_MAX_PROMOTE = 2
_DEFAULT_HYSTERESIS = 1.05
_SLICE_SPLIT_MIN_BYTES = 8 * 1024 * 1024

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


@dataclass
class _WavePlan:
    plan: ExchangePlan
    max_misses: int
    wave_slots: int
    use_double_buffer: bool
    can_pipeline: bool = False
    gpu: tuple[WaveStreams, torch.cuda.Stream] | None = None
    wave0_staged: bool = False
    on_copy_stream: bool = False
    pending_complete: Callable[[], None] | None = None
    pipeline: MailboxPipeline | None = None

    @property
    def max_waves(self) -> int:
        return (self.max_misses + self.wave_slots - 1) // self.wave_slots


@dataclass(frozen=True)
class OffloadRuntime:
    device: torch.device
    device_slabs: tuple[torch.Tensor, ...]
    slab_layout: SlabLayout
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
    ) -> Callable[[], None] | None:
        count = range_end - range_start
        if count <= 0:
            return None
        self.mailbox.validate_status()
        if self.mailbox.mailbox is None:
            return None
        if (
            not is_async
            and self.mailbox.num_free_rings >= 2
            and count >= 4
            and count <= self.mailbox.max_entries
            and count * sum(self.slab_transfer_bytes) >= _SLICE_SPLIT_MIN_BYTES
        ):
            # Split large waves across both rings so half-0 PCIe overlaps half-1 NVMe!
            mid = range_start + (count // 2)
            pipeline = self.mailbox.open_pipeline()
            exception_active = False
            try:
                for start, end in ((range_start, mid), (mid, range_end)):
                    pipeline.push(
                        self.stage_slices(
                            plan, start, end, destination_slot_base + (start - range_start), is_async=True
                        )
                    )
            except BaseException:
                exception_active = True
                raise
            finally:
                pipeline.drain(exception_active=exception_active)
            return None
        return self.mailbox.stage_slabs(
            self.device_slabs,
            plan,
            layout=self.slab_layout,
            slot_start=0 if plan.dst_slots is not None else destination_slot_base,
            slice_range=(range_start, count),
            tag=self.tag,
            is_async=is_async,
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

    @contextlib.contextmanager
    def _stream_cleanup(
        self, stream: torch.cuda.Stream | None, *, exception_active: bool
    ) -> Generator[None]:
        stream_ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with (
            torch.inference_mode(False),
            enter_device_context(self.device),
            with_error_suppressed(exception_active),
            stream_ctx,
        ):
            yield

    def _run_on_copy_stream(
        self, streams: WaveStreams, compute_stream: torch.cuda.Stream, work: Callable[[], object]
    ) -> None:
        copy_stream = streams.copy_stream
        with enter_device_context(self.device):
            streams.plan_ready.record(compute_stream)
            copy_stream.wait_event(streams.plan_ready)
            try:
                with torch.cuda.stream(copy_stream):
                    work()
                    streams.wave_ready[0].record(copy_stream)
            except BaseException:
                with contextlib.suppress(BaseException):
                    streams.copy_join.record(copy_stream)
                    compute_stream.wait_event(streams.copy_join)
                raise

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
            self._run_on_copy_stream(
                streams, entering_stream, lambda: self.stage_slices(plan, 0, max_misses, 0)
            )
            return lambda: entering_stream.wait_event(streams.wave_ready[0])
        if max_misses <= self.mailbox.max_entries:
            with enter_device_context(self.device):
                return self.stage_slices(plan, 0, max_misses, 0, is_async=True)
        return lambda: self.stage_slices(plan, 0, max_misses, 0)

    def _plan_waves(
        self,
        streams: WaveStreams | None,
        compute_stream: torch.cuda.Stream | None,
        span: SliceModuleSpan,
        ids: torch.Tensor,
        *,
        decay: float,
    ) -> _WavePlan:
        self.mailbox.validate_status()
        plan = cache_plan_waves_(
            ids, self.directory,
            item_offset=span.slice_offset, item_count=span.num_slices,
            update_stats=True, decay=decay,
            out_fetch_items=self.fetch_slices_gpu, out_num_ops=self.num_operations_gpu,
        )
        gpu = (streams, compute_stream) if streams is not None and compute_stream is not None else None
        num_scratch = self.directory.num_scratch
        use_double_buffer = gpu is not None and num_scratch >= 2 and num_scratch % 2 == 0
        wave_slots = num_scratch // 2 if use_double_buffer else num_scratch
        max_misses = min(int(ids.numel()), span.num_offloadable)
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        can_pipeline = (
            use_double_buffer
            and self.mailbox.num_rings >= 2
            and wave_slots <= self.mailbox.max_entries
            and max_waves >= 2
        )
        return _WavePlan(
            plan, max_misses, wave_slots, use_double_buffer, can_pipeline=can_pipeline, gpu=gpu
        )

    def _record_control_d2h(
        self, streams: WaveStreams, plan: ExchangePlan, stream: torch.cuda.Stream
    ) -> None:
        with enter_device_context(self.device), torch.inference_mode(False):
            self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
        streams.control_d2h.record(stream)

    def _stage_wave_slices(
        self, wave: _WavePlan, index: int, buffer_index: int, *, is_async: bool = False
    ) -> Callable[[], None] | None:
        wave_start = index * wave.wave_slots
        destination_base = self.directory.num_resident + (
            buffer_index * wave.wave_slots if wave.use_double_buffer else 0
        )
        return self.stage_slices(
            wave.plan, wave_start, min(wave_start + wave.wave_slots, wave.max_misses),
            destination_base, is_async=is_async,
        )

    def _push_wave(self, wave: _WavePlan, index: int) -> None:
        assert wave.pipeline is not None
        wave.pipeline.push(self._stage_wave_slices(wave, index, index & 1, is_async=True))

    def _finish_wave_into(self, wave: _WavePlan, index: int, buffer_index: int) -> None:
        assert wave.pipeline is not None
        wave.pipeline.finish_next()
        cache_build_wave_map_(
            wave.plan, self.directory, index, out=self.wave_maps[buffer_index], double_buffer=True
        )

    def _finish_wave(self, wave: _WavePlan, *, exception_active: bool) -> None:
        complete, wave.pending_complete = wave.pending_complete, None
        pipeline, wave.pipeline = wave.pipeline, None
        on_copy_stream, wave.on_copy_stream = wave.on_copy_stream, False
        has_pipeline = pipeline is not None and not pipeline.is_empty
        if complete is None and not has_pipeline and not on_copy_stream:
            return
        compute_stream = wave.gpu[1] if wave.gpu is not None else None
        with self._stream_cleanup(compute_stream, exception_active=exception_active):
            if complete is not None:
                complete()
            if (has_pipeline or on_copy_stream) and wave.gpu is not None:
                streams, stream = wave.gpu
                drain_failed = False
                try:
                    if has_pipeline:
                        # Order copy_stream after in-flight compute kernels (e.g. early break
                        # mid-wave) before draining a pending wave targeting the active scratch half.
                        streams.plan_ready.record(stream)
                        streams.copy_stream.wait_event(streams.plan_ready)
                        with torch.cuda.stream(streams.copy_stream):
                            assert pipeline is not None
                            pipeline.drain(exception_active=exception_active)
                except BaseException:
                    drain_failed = True
                    if pipeline is not None and not pipeline.is_empty:
                        copy_ctx = (
                            torch.cuda.stream(streams.copy_stream)
                            if self.device.type == "cuda"
                            else contextlib.nullcontext()
                        )
                        with contextlib.suppress(BaseException), copy_ctx:
                            pipeline.drain(exception_active=True)
                    raise
                finally:
                    with with_error_suppressed(exception_active or drain_failed):
                        streams.copy_join.record(streams.copy_stream)
                        stream.wait_event(streams.copy_join)

    def _stage_wave0_on_copy_stream(self, wave: _WavePlan, *, capturing: bool) -> None:
        assert wave.gpu is not None
        streams, compute_stream = wave.gpu

        def _stage() -> None:
            if not capturing:
                self._record_control_d2h(streams, wave.plan, streams.copy_stream)
            if wave.can_pipeline:
                wave.pipeline = self.mailbox.open_pipeline()
                self._push_wave(wave, 0)
                self._push_wave(wave, 1)
                self._finish_wave_into(wave, 0, 0)
            else:
                self._stage_wave(wave, 0, 0)

        self._run_on_copy_stream(streams, compute_stream, _stage)
        wave.on_copy_stream = wave.wave0_staged = True

    def _start_wave_prefetch(
        self, wave: _WavePlan, *, use_copy_stream: bool, capturing: bool
    ) -> None:
        if wave.max_misses <= 0:
            return
        if use_copy_stream and wave.gpu is not None:
            self._stage_wave0_on_copy_stream(wave, capturing=capturing)
            return
        if min(wave.wave_slots, wave.max_misses) <= self.mailbox.max_entries:
            with enter_device_context(self.device):
                if not capturing and wave.gpu is not None:
                    self._record_control_d2h(wave.gpu[0], wave.plan, wave.gpu[1])
                wave.pending_complete = self._stage_wave(wave, 0, 0, is_async=True)
            wave.wave0_staged = True

    def _prepare_wave_step(self, wave: _WavePlan, index: int, num_waves: int) -> int:
        buffer_index = index & 1 if wave.use_double_buffer else 0
        if wave.on_copy_stream and wave.gpu is not None:
            streams, compute_stream = wave.gpu
            compute_stream.wait_event(streams.wave_ready[buffer_index])
            if not wave.use_double_buffer:
                # Odd-scratch Wave 0 finished on copy_stream; waiting on wave_ready[0] joins it.
                wave.on_copy_stream = False
        elif not (index == 0 and wave.wave0_staged):
            with enter_device_context(self.device):
                self._stage_wave(wave, index, 0)

        if wave.use_double_buffer and index + 1 < num_waves and wave.gpu is not None:
            streams, compute_stream = wave.gpu
            next_index = (index + 1) & 1
            with enter_device_context(self.device):
                if not wave.on_copy_stream:
                    streams.plan_ready.record(compute_stream)
                    streams.copy_stream.wait_event(streams.plan_ready)
                    wave.on_copy_stream = True
                with torch.cuda.stream(streams.copy_stream):
                    if wave.can_pipeline:
                        if wave.pipeline is None:
                            wave.pipeline = self.mailbox.open_pipeline()
                            self._push_wave(wave, index + 1)
                        if index + 2 < num_waves:
                            self._push_wave(wave, index + 2)
                        if index >= 1:
                            streams.copy_stream.wait_event(streams.wave_done[next_index])
                        self._finish_wave_into(wave, index + 1, next_index)
                    else:
                        if index >= 1:
                            streams.copy_stream.wait_event(streams.wave_done[next_index])
                        self._stage_wave(wave, index + 1, next_index)
                    streams.wave_ready[next_index].record(streams.copy_stream)
        return buffer_index

    def _stream_wave_plan(
        self,
        wave: _WavePlan,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        capturing: bool,
    ) -> Generator[SlicePass]:
        start, end = span.slice_offset, span.slice_offset + span.num_slices
        if wave.max_misses == 0:
            yield views, ids, self.directory.item_to_slot[start:end], False
            return

        exception_active = False
        try:
            if not wave.wave0_staged:
                if wave.use_double_buffer:
                    self._stage_wave0_on_copy_stream(wave, capturing=capturing)
                elif not capturing and wave.gpu is not None:
                    self._record_control_d2h(wave.gpu[0], wave.plan, wave.gpu[1])

            yield views, ids, self.directory.item_to_slot[start:end], False

            if wave.pending_complete is not None:
                complete, wave.pending_complete = wave.pending_complete, None
                with torch.inference_mode(False), enter_device_context(self.device):
                    complete()

            num_waves = self._resolve_num_waves(wave, capturing=capturing)
            for index in range(num_waves):
                buffer_index = self._prepare_wave_step(wave, index, num_waves)
                yield views, ids, self.wave_maps[buffer_index][start:end], True
                if wave.use_double_buffer and wave.gpu is not None:
                    wave.gpu[0].wave_done[buffer_index].record(wave.gpu[1])
        except BaseException as exc:
            exception_active = not isinstance(exc, GeneratorExit)
            raise
        finally:
            self._finish_wave(wave, exception_active=exception_active)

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
        prefetched_wave: _WavePlan | None = None
        active_wave_generator: Generator[SlicePass] | None = None
        use_copy_stream = store.runtime.backend == "cuda" and streams is not None
        if ids.numel() <= max_active:
            plan, max_misses = self.plan_decode(span, ids, promote=promote, decay=decay)
            assert plan.slot_ids is not None
            decode_slot_ids = plan.slot_ids
            pending_complete = self._start_decode_prefetch(
                plan, max_misses,
                entering_stream=entering_stream, streams=streams, use_copy_stream=use_copy_stream,
            )
        else:
            prefetched_wave = self._plan_waves(streams, entering_stream, span, ids, decay=decay)
            try:
                self._start_wave_prefetch(
                    prefetched_wave, use_copy_stream=use_copy_stream, capturing=capturing
                )
            except BaseException:
                self._finish_wave(prefetched_wave, exception_active=True)
                raise

        def _resolve() -> Iterator[SlicePass]:
            nonlocal active_wave_generator, pending_complete
            if (
                entering_stream is not None
                and get_current_stream_handle(self.device) != int(entering_stream.cuda_stream)
            ):
                raise RuntimeError(
                    "prefetch_slices() take_slices() must stay on the same CUDA/HIP stream that entered it."
                )
            if decode_slot_ids is not None:
                complete, pending_complete = pending_complete, None
                if complete is not None:
                    with torch.inference_mode(False), enter_device_context(self.device):
                        complete()
                return iter(((views, decode_slot_ids, None, False),))
            assert prefetched_wave is not None
            active_wave_generator = self._stream_wave_plan(
                prefetched_wave, span, views, ids, capturing=capturing
            )
            return active_wave_generator

        def _finalize(exception_active: bool) -> None:
            nonlocal pending_complete
            complete, pending_complete = pending_complete, None
            if complete is not None:
                with self._stream_cleanup(entering_stream, exception_active=exception_active):
                    complete()
                return
            try:
                if active_wave_generator is not None:
                    with self._stream_cleanup(entering_stream, exception_active=exception_active):
                        active_wave_generator.close()
            finally:
                if prefetched_wave is not None:
                    self._finish_wave(prefetched_wave, exception_active=exception_active)

        with enter_prefetch_scope(
            _resolve, label="prefetch_slices()", take_label="take_slices()", on_finish=_finalize
        ) as take:
            yield take

    def _stage_wave(
        self, wave: _WavePlan, index: int, buffer_index: int, *, is_async: bool = False
    ) -> Callable[[], None] | None:
        cache_build_wave_map_(
            wave.plan, self.directory, index,
            out=self.wave_maps[buffer_index], double_buffer=wave.use_double_buffer,
        )
        return self._stage_wave_slices(wave, index, buffer_index, is_async=is_async)

    def _resolve_num_waves(self, wave: _WavePlan, *, capturing: bool) -> int:
        if capturing or self.device.type == "meta":
            return wave.max_waves
        if wave.gpu is not None:
            wave.gpu[0].control_d2h.synchronize()
        actual = int(self.num_operations_host[0].item())
        return 0 if actual <= 0 else min(wave.max_waves, (actual + wave.wave_slots - 1) // wave.wave_slots)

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
        compute_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        wave = self._plan_waves(streams, compute_stream, span, ids, decay=decay)
        yield from self._stream_wave_plan(wave, span, views, ids, capturing=capturing)


@dataclass(frozen=True)
class LoadedSliceState:
    device_slabs: tuple[torch.Tensor, ...]  # (device_fixed, *device_payloads)
    device_offsets: tuple[torch.Tensor, ...]
    device_offsets_host: tuple[tuple[int, ...], ...]
    views: Mapping[str, torch.Tensor]
    offload: OffloadRuntime | None
    vram_bytes: int
    initial_resident_slices: frozenset[int] = frozenset()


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
        store.runtime,
        device,
        store=store,
        max_entries=compute_mailbox_max_entries(config.max_active),
        max_slabs=num_slabs,
        max_slab_bytes=slab_transfer_bytes,
        max_bounce_entries=min(config.max_active, compute_mailbox_max_entries(config.max_active)),
        enable_evict=False,
        guard=guard,
        num_rings=2,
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
            tag = mailbox.register_weight_slabs(all_entry_ids, list(slab_transfer_bytes), keep_alive)
    except BaseException:
        with contextlib.suppress(BaseException):
            mailbox.close()
        raise

    return OffloadRuntime(
        device=device,
        device_slabs=device_slabs,
        slab_layout=SlabLayout((None, *device_offsets), slab_transfer_bytes, slice_bytes_gpu),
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
