"""Internal offload runtime construction, decode prefetch, and unified wave streaming for `SliceLoader`."""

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
from ._slice_layout import SliceModuleSpan
from ._slice_rebalance import SliceBudgetConfig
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
    """Dedicated CUDA copy stream + sync events (allocated only for NVIDIA CUDA backend)."""

    copy_stream: torch.cuda.Stream
    plan_ready: torch.cuda.Event
    copy_join: torch.cuda.Event
    wave_ready: tuple[torch.cuda.Event, torch.cuda.Event]
    wave_done: tuple[torch.cuda.Event, torch.cuda.Event]

    @classmethod
    def create(cls, device: torch.device) -> WaveStreams:
        def _ev() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=False)

        with torch.cuda.device(device):
            return cls(
                torch.cuda.Stream(device=device), _ev(), _ev(), (_ev(), _ev()), (_ev(), _ev())
            )


class _EagerStreamState:
    """Serialize alternating eager CUDA/HIP streams onto one `HostMailbox` (zero events in capture)."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._eager_stream: int | None = None
        self._done_event: torch.cuda.Event | None = None

    def enter(self, *, capturing: bool) -> torch.cuda.Stream | None:
        if self._device.type != "cuda":
            return None
        stream = torch.cuda.current_stream(self._device)
        if (
            not capturing
            and self._eager_stream is not None
            and self._eager_stream != int(stream.cuda_stream)
            and self._done_event is not None
        ):
            with enter_device_context(self._device):
                stream.wait_event(self._done_event)
        return stream

    def finish(
        self, stream: torch.cuda.Stream | None, *, capturing: bool, exception_active: bool
    ) -> None:
        if not capturing and stream is not None:
            with enter_device_context(self._device), with_error_suppressed(exception_active):
                if self._done_event is None:
                    self._done_event = torch.cuda.Event(enable_timing=False)
                self._done_event.record(stream)
                self._eager_stream = int(stream.cuda_stream)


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
    can_async_wave: bool
    can_pipeline_copy: bool
    compute_stream: torch.cuda.Stream | None
    started: bool = False
    on_copy_stream: bool = False
    pipeline: MailboxPipeline | None = None

    @property
    def max_waves(self) -> int:
        return (self.max_misses + self.wave_slots - 1) // self.wave_slots


@dataclass(frozen=True)
class SliceOffloadRuntime:
    """Active offloaded slice staging runtime owning `HostMailbox`, `SlotDirectory`, and CUDA streams."""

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
    streams: WaveStreams | None
    control_d2h: torch.cuda.Event | None
    eager_state: _EagerStreamState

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
            and 4 <= count <= self.mailbox.max_entries
            and count * sum(self.slab_transfer_bytes) >= _SLICE_SPLIT_MIN_BYTES
        ):
            # Split large waves across both rings so half-0 PCIe overlaps half-1 NVMe.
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

    def _plan_decode(
        self, span: SliceModuleSpan, ids: torch.Tensor, *, promote: bool, decay: float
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

    def _plan_waves(
        self, compute_stream: torch.cuda.Stream | None, span: SliceModuleSpan, ids: torch.Tensor, *, decay: float
    ) -> _WavePlan:
        self.mailbox.validate_status()
        plan = cache_plan_waves_(
            ids,
            self.directory,
            item_offset=span.slice_offset,
            item_count=span.num_slices,
            update_stats=True,
            decay=decay,
            out_fetch_items=self.fetch_slices_gpu,
            out_num_ops=self.num_operations_gpu,
        )
        num_scratch = self.directory.num_scratch
        even_scratch = num_scratch >= 2 and num_scratch % 2 == 0
        use_copy = self.streams is not None and compute_stream is not None
        can_single_lookahead = (
            not use_copy
            and self.device.type == "cuda"
            and self.mailbox.num_rings >= 2
            and even_scratch
            and (num_scratch // 2) <= self.mailbox.max_entries
        )
        use_double_buffer = (use_copy and even_scratch) or can_single_lookahead
        wave_slots = num_scratch // 2 if use_double_buffer else num_scratch
        max_misses = min(int(ids.numel()), span.num_offloadable)
        max_waves = (max_misses + wave_slots - 1) // wave_slots
        can_async_wave = min(wave_slots, max_misses) <= self.mailbox.max_entries
        can_pipeline_copy = (
            use_copy
            and use_double_buffer
            and self.mailbox.num_rings >= 2
            and wave_slots <= self.mailbox.max_entries
            and max_waves >= 2
        )
        return _WavePlan(
            plan, max_misses, wave_slots, use_double_buffer, can_async_wave, can_pipeline_copy, compute_stream
        )

    @contextlib.contextmanager
    def _stream_cleanup(self, stream: torch.cuda.Stream | None, *, exception_active: bool) -> Generator[None]:
        stream_ctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
        with (
            torch.inference_mode(False),
            enter_device_context(self.device),
            with_error_suppressed(exception_active),
            stream_ctx,
        ):
            yield

    def _run_on_copy_stream(self, compute_stream: torch.cuda.Stream, work: Callable[[], object]) -> None:
        assert self.streams is not None
        streams = self.streams
        with enter_device_context(self.device):
            streams.plan_ready.record(compute_stream)
            streams.copy_stream.wait_event(streams.plan_ready)
            try:
                with torch.cuda.stream(streams.copy_stream):
                    work()
                    streams.wave_ready[0].record(streams.copy_stream)
            except BaseException:
                with contextlib.suppress(BaseException):
                    streams.copy_join.record(streams.copy_stream)
                    compute_stream.wait_event(streams.copy_join)
                raise

    def _record_control_d2h(self, plan: ExchangePlan, stream: torch.cuda.Stream) -> None:
        if self.control_d2h is not None:
            with enter_device_context(self.device), torch.inference_mode(False):
                self.num_operations_host.copy_(plan.num_ops, non_blocking=True)
            self.control_d2h.record(stream)

    def _stage_wave_slices(
        self, wave: _WavePlan, index: int, buffer_index: int, *, is_async: bool = False
    ) -> Callable[[], None] | None:
        start = index * wave.wave_slots
        dst_base = self.directory.num_resident + (buffer_index * wave.wave_slots if wave.use_double_buffer else 0)
        return self.stage_slices(
            wave.plan, start, min(start + wave.wave_slots, wave.max_misses), dst_base, is_async=is_async
        )

    def _stage_wave(self, wave: _WavePlan, index: int, buffer_index: int) -> None:
        cache_build_wave_map_(
            wave.plan, self.directory, index, out=self.wave_maps[buffer_index], double_buffer=wave.use_double_buffer
        )
        self._stage_wave_slices(wave, index, buffer_index)

    def _push_wave(self, wave: _WavePlan, index: int) -> None:
        if wave.pipeline is None:
            wave.pipeline = self.mailbox.open_pipeline()
        buf_idx = index & 1 if wave.use_double_buffer else 0
        wave.pipeline.push(self._stage_wave_slices(wave, index, buf_idx, is_async=True))

    def _finish_wave_into(self, wave: _WavePlan, index: int, buffer_index: int) -> None:
        assert wave.pipeline is not None
        wave.pipeline.finish_next()
        cache_build_wave_map_(
            wave.plan, self.directory, index, out=self.wave_maps[buffer_index], double_buffer=wave.use_double_buffer
        )

    def _start_wave0(self, wave: _WavePlan, *, capturing: bool) -> None:
        if wave.started or wave.max_misses <= 0:
            return
        wave.started = True
        if self.streams is not None and wave.compute_stream is not None:
            streams = self.streams

            def _stage() -> None:
                if not capturing:
                    self._record_control_d2h(wave.plan, streams.copy_stream)
                if wave.can_pipeline_copy:
                    self._push_wave(wave, 0)
                    self._push_wave(wave, 1)
                    self._finish_wave_into(wave, 0, 0)
                else:
                    self._stage_wave(wave, 0, 0)

            self._run_on_copy_stream(wave.compute_stream, _stage)
            wave.on_copy_stream = True
            return

        with enter_device_context(self.device):
            if not capturing and wave.compute_stream is not None:
                self._record_control_d2h(wave.plan, wave.compute_stream)
            if wave.can_async_wave:
                self._push_wave(wave, 0)

    def _resolve_num_waves(self, wave: _WavePlan, *, capturing: bool) -> int:
        if capturing or self.device.type == "meta":
            return wave.max_waves
        if self.control_d2h is not None:
            self.control_d2h.synchronize()
        actual = int(self.num_operations_host[0].item())
        return 0 if actual <= 0 else min(wave.max_waves, (actual + wave.wave_slots - 1) // wave.wave_slots)

    def _stage_next_copy_wave(
        self, streams: WaveStreams, compute_stream: torch.cuda.Stream, wave: _WavePlan, index: int, num_waves: int
    ) -> None:
        next_index = (index + 1) & 1
        with enter_device_context(self.device):
            if not wave.on_copy_stream:
                streams.plan_ready.record(compute_stream)
                streams.copy_stream.wait_event(streams.plan_ready)
                wave.on_copy_stream = True
            with torch.cuda.stream(streams.copy_stream):
                if wave.can_pipeline_copy:
                    if wave.pipeline is None:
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

    def _prepare_wave_step(self, wave: _WavePlan, index: int, num_waves: int) -> int:
        buffer_index = index & 1 if wave.use_double_buffer else 0
        if self.streams is not None and wave.compute_stream is not None:
            streams, compute_stream = self.streams, wave.compute_stream
            if wave.on_copy_stream:
                compute_stream.wait_event(streams.wave_ready[buffer_index])
                if not wave.use_double_buffer:
                    wave.on_copy_stream = False
            else:
                with enter_device_context(self.device):
                    self._stage_wave(wave, index, 0)
            if wave.use_double_buffer and index + 1 < num_waves:
                self._stage_next_copy_wave(streams, compute_stream, wave, index, num_waves)
            return buffer_index

        with enter_device_context(self.device):
            if wave.pipeline is not None and not wave.pipeline.is_empty:
                self._finish_wave_into(wave, index, buffer_index)
            else:
                self._stage_wave(wave, index, buffer_index)
            if wave.use_double_buffer and wave.can_async_wave and index + 1 < num_waves:
                self._push_wave(wave, index + 1)
        return buffer_index

    def _finish_wave(self, wave: _WavePlan, *, exception_active: bool) -> None:
        pipeline, wave.pipeline = wave.pipeline, None
        on_copy_stream, wave.on_copy_stream = wave.on_copy_stream, False
        has_pipeline = pipeline is not None and not pipeline.is_empty
        if not has_pipeline and not on_copy_stream:
            return
        with self._stream_cleanup(wave.compute_stream, exception_active=exception_active):
            if on_copy_stream and self.streams is not None and wave.compute_stream is not None:
                streams, compute_stream = self.streams, wave.compute_stream
                drain_failed = False
                try:
                    if has_pipeline:
                        # Order copy_stream after in-flight compute kernels before draining pending wave.
                        streams.plan_ready.record(compute_stream)
                        streams.copy_stream.wait_event(streams.plan_ready)
                        with torch.cuda.stream(streams.copy_stream):
                            assert pipeline is not None
                            pipeline.drain(exception_active=exception_active)
                except BaseException:
                    drain_failed = True
                    if pipeline is not None and not pipeline.is_empty:
                        with contextlib.suppress(BaseException), torch.cuda.stream(streams.copy_stream):
                            pipeline.drain(exception_active=True)
                    raise
                finally:
                    with with_error_suppressed(exception_active or drain_failed):
                        streams.copy_join.record(streams.copy_stream)
                        compute_stream.wait_event(streams.copy_join)
            elif has_pipeline:
                assert pipeline is not None
                pipeline.drain(exception_active=exception_active)

    def _stream_waves(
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
            self._start_wave0(wave, capturing=capturing)
            yield views, ids, self.directory.item_to_slot[start:end], False

            num_waves = self._resolve_num_waves(wave, capturing=capturing)
            for index in range(num_waves):
                buffer_index = self._prepare_wave_step(wave, index, num_waves)
                yield views, ids, self.wave_maps[buffer_index][start:end], True
                if wave.use_double_buffer and self.streams is not None and wave.compute_stream is not None:
                    self.streams.wave_done[buffer_index].record(wave.compute_stream)
        except BaseException as exc:
            exception_active = not isinstance(exc, GeneratorExit)
            raise
        finally:
            self._finish_wave(wave, exception_active=exception_active)

    def stream_passes(
        self,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        max_active: int,
        promote: bool,
        decay: float,
        capturing: bool,
        compute_stream: torch.cuda.Stream | None,
    ) -> Iterator[SlicePass]:
        if ids.numel() <= max_active:
            plan, max_misses = self._plan_decode(span, ids, promote=promote, decay=decay)
            if max_misses > 0:
                self.stage_slices(plan, 0, max_misses, 0)
            assert plan.slot_ids is not None
            yield views, plan.slot_ids, None, False
            return
        wave = self._plan_waves(compute_stream, span, ids, decay=decay)
        yield from self._stream_waves(wave, span, views, ids, capturing=capturing)

    def _start_decode_prefetch(
        self, plan: ExchangePlan, max_misses: int, compute_stream: torch.cuda.Stream | None
    ) -> Callable[[bool], object] | None:
        if max_misses <= 0:
            return None
        if self.streams is not None and compute_stream is not None:
            ready = self.streams.wave_ready[0]
            self._run_on_copy_stream(compute_stream, lambda: self.stage_slices(plan, 0, max_misses, 0))
            return lambda _exc: compute_stream.wait_event(ready)
        if max_misses <= self.mailbox.max_entries:
            pipeline = self.mailbox.open_pipeline()
            with enter_device_context(self.device):
                pipeline.push(self.stage_slices(plan, 0, max_misses, 0, is_async=True))
            return lambda exc: pipeline.drain(exception_active=exc)
        return lambda _exc: self.stage_slices(plan, 0, max_misses, 0)

    @contextlib.contextmanager
    def prefetch_passes(
        self,
        span: SliceModuleSpan,
        views: Mapping[str, torch.Tensor],
        ids: torch.Tensor,
        *,
        max_active: int,
        promote: bool,
        decay: float,
        capturing: bool,
        compute_stream: torch.cuda.Stream | None,
    ) -> Generator[Callable[[], Iterator[SlicePass]]]:
        decode_slot_ids: torch.Tensor | None = None
        finish_decode: Callable[[bool], object] | None = None
        prefetched_wave: _WavePlan | None = None
        active_wave_generator: Generator[SlicePass] | None = None

        if ids.numel() <= max_active:
            plan, max_misses = self._plan_decode(span, ids, promote=promote, decay=decay)
            assert plan.slot_ids is not None
            decode_slot_ids = plan.slot_ids
            finish_decode = self._start_decode_prefetch(plan, max_misses, compute_stream)
        else:
            prefetched_wave = self._plan_waves(compute_stream, span, ids, decay=decay)
            try:
                self._start_wave0(prefetched_wave, capturing=capturing)
            except BaseException:
                self._finish_wave(prefetched_wave, exception_active=True)
                raise

        def _resolve() -> Iterator[SlicePass]:
            nonlocal active_wave_generator, finish_decode
            if (
                compute_stream is not None
                and get_current_stream_handle(self.device) != int(compute_stream.cuda_stream)
            ):
                raise RuntimeError(
                    "prefetch_slices() take_slices() must stay on the same CUDA/HIP stream that entered it."
                )
            if decode_slot_ids is not None:
                complete, finish_decode = finish_decode, None
                if complete is not None:
                    with torch.inference_mode(False), enter_device_context(self.device):
                        complete(False)
                return iter(((views, decode_slot_ids, None, False),))
            assert prefetched_wave is not None
            active_wave_generator = self._stream_waves(
                prefetched_wave, span, views, ids, capturing=capturing
            )
            return active_wave_generator

        def _finalize(exception_active: bool) -> None:
            nonlocal finish_decode
            complete, finish_decode = finish_decode, None
            if complete is not None:
                with self._stream_cleanup(compute_stream, exception_active=exception_active):
                    complete(exception_active)
                return
            try:
                if active_wave_generator is not None:
                    with self._stream_cleanup(compute_stream, exception_active=exception_active):
                        active_wave_generator.close()
            finally:
                if prefetched_wave is not None:
                    self._finish_wave(prefetched_wave, exception_active=exception_active)

        with enter_prefetch_scope(
            _resolve, label="prefetch_slices()", take_label="take_slices()", on_finish=_finalize
        ) as take:
            yield take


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
) -> SliceOffloadRuntime:
    num_tables = config.layout.num_offset_tables
    offloaded_tiers = [
        tier
        for tier, num_resident in zip(config.tiers, tier_num_resident, strict=True)
        if not tier.always_resident and num_resident < tier.num_slices
    ]
    offloaded_slices = {slice_id for tier in offloaded_tiers for slice_id in tier.slice_ids}
    slab_transfer_bytes = (config.layout.record_stride_bytes, *scratch_strides)

    # Gate WaveStreams strictly on NVIDIA CUDA: ROCm/HIP (`device.type == "cuda"`,
    # `backend == "hip"`), `fake`, and `meta` stay 100% single-stream across all waves 0..N.
    streams = (
        WaveStreams.create(device)
        if device.type == "cuda" and store.runtime.backend == "cuda"
        else None
    )
    control_d2h: torch.cuda.Event | None = None
    if device.type == "cuda":
        with enter_device_context(device):
            control_d2h = torch.cuda.Event(enable_timing=False)

    with torch.inference_mode(False):
        slice_bytes_gpu: tuple[torch.Tensor | None, ...] = (
            None,
            *(
                torch.tensor(
                    [
                        storage_ids.slice_payload_bytes[s][t] if s in offloaded_slices else 0
                        for s in range(config.num_slices)
                    ],
                    dtype=torch.int32,
                    device=device,
                )
                for t in range(num_tables)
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
            (1,),
            dtype=torch.int32,
            device="meta" if device.type == "meta" else "cpu",
            pin_memory=device.type == "cuda",
        )

    max_entries = compute_mailbox_max_entries(config.max_active)
    mailbox = MailboxHandle(
        store.runtime,
        device,
        store=store,
        max_entries=max_entries,
        max_slabs=len(slab_transfer_bytes),
        max_slab_bytes=slab_transfer_bytes,
        max_bounce_entries=min(config.max_active, max_entries),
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
                    storage_ids.payload_entry_ids[s if s in offloaded_slices else first_offloaded][t]
                    for s in range(config.num_slices)
                ]
                for t in range(num_tables)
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

    return SliceOffloadRuntime(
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
        streams=streams,
        control_d2h=control_d2h,
        eager_state=_EagerStreamState(device),
    )
