"""Internal host-to-GPU transfer, stream-pair, and `HostMailbox` staging helpers."""

from __future__ import annotations

import contextlib
import math
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import torch
from piper_kernels.cache import (
    ExchangePlan,
    HostMailbox,
    cache_exchange_slabs_,
    host_mailbox_specs,
)

from . import _core
from ._packing import align_up, compute_allocated_device_bytes
from .checkpoint import FileTensor, WeightSource
from .host_store import GpuRuntime, HostStore

StageBatchCallback = Callable[[Sequence[int], Sequence[torch.Tensor], int], None]
OnTicketCallback = Callable[[int, Sequence[torch.Tensor]], None]
EntryGuard = _core.EntryGuard


@dataclass(frozen=True)
class SlabLayout:
    slot_offsets: Sequence[torch.Tensor | None] | None = None
    slot_bytes: Sequence[int] | None = None
    item_bytes: Sequence[torch.Tensor | None] | None = None


@dataclass(frozen=True)
class _SpanStage:
    tag: int
    ids: torch.Tensor
    num_operations: torch.Tensor
    slot_offsets: torch.Tensor
    item_bytes: torch.Tensor
    slot_bytes: int
    segment_bytes: int
    total_bytes: int


@dataclass(eq=False)
class _MailboxRing:
    stager: _core.MailboxStager | None
    mailbox: HostMailbox | None
    vram_bytes: int
    in_flight: bool = False
    keep_alive_ids: set[int] = field(default_factory=set)


class MailboxPipeline:
    """FIFO multi-ring async submission queue backed by a `MailboxHandle`."""

    def __init__(self, mailbox: MailboxHandle) -> None:
        self._mailbox = mailbox
        self._pending: deque[Callable[[], None]] = deque()

    @property
    def can_pipeline(self) -> bool:
        return self._mailbox.num_rings >= 2

    @property
    def is_empty(self) -> bool:
        return not self._pending

    def push(self, complete: Callable[[], None] | None) -> bool:
        if complete is None:
            return False
        self._pending.append(complete)
        return True

    def finish_next(self) -> bool:
        if not self._pending:
            return False
        self._pending.popleft()()
        return True

    def drain(self, *, exception_active: bool = False) -> None:
        first_error: BaseException | None = None
        while self._pending:
            try:
                self._pending.popleft()()
            except BaseException as error:
                if not exception_active and first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


def require_open_mailbox(mailbox: MailboxHandle | None, label: str) -> MailboxHandle:
    """Validate that `mailbox` is open and healthy, raising `RuntimeError` otherwise."""
    if mailbox is None or not mailbox.is_open:
        raise RuntimeError(f"HostMailbox is not open for {label}.")
    mailbox.validate_status()
    return mailbox


def enter_device_context(device: torch.device, *, enabled: bool = True) -> contextlib.AbstractContextManager[object]:
    """Activate `device` when it is a live CUDA/HIP device and `enabled` is true."""
    return torch.cuda.device(device) if enabled and device.type == "cuda" else contextlib.nullcontext()


def get_current_stream_handle(device: torch.device) -> int:
    """Return opaque CUDA/HIP stream pointer (`0` for CPU/fake devices)."""
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def can_use_mailbox(store: HostStore, device: torch.device) -> bool:
    """Return True when `device` + `store` back offload transfers with a `MailboxStager`."""
    return device.type == "cuda" or (device.type == "cpu" and store.runtime.backend == "fake")


_MAILBOX_MIN_ENTRIES = 16
_MAILBOX_BASE_MAX_ENTRIES = 256
_MAILBOX_MAX_ENTRIES = 2048
_MAILBOX_BOUNCE_BUDGET_BYTES = 20 * 1024 * 1024


def compute_mailbox_max_entries(requested: int, *, entry_bytes: int | None = None) -> int:
    """Round `requested` up to a valid `HostMailbox` power-of-two capacity in `[16, 2048]`.

    Scales above 256 (up to 2048) only when `entry_bytes` fits within the ~20 MiB per-direction
    coherent bounce budget, preventing large-entry caches from over-allocating bounce RAM.
    """
    limit = _MAILBOX_BASE_MAX_ENTRIES
    if entry_bytes is not None and entry_bytes > 0:
        budget_slots = _MAILBOX_BOUNCE_BUDGET_BYTES // align_up(entry_bytes, 64)
        if budget_slots >= _MAILBOX_BASE_MAX_ENTRIES:
            limit = min(_MAILBOX_MAX_ENTRIES, 1 << (budget_slots.bit_length() - 1))
    clamped = max(_MAILBOX_MIN_ENTRIES, min(limit, int(requested)))
    return 1 << (clamped - 1).bit_length()


def compute_mailbox_vram_bytes(max_entries: int, max_slabs: int) -> int:
    """Return exact GPU control-tensor VRAM bytes for one `HostMailbox`."""
    specs = host_mailbox_specs(num_slots=2, max_items=max_entries, max_slabs=max_slabs)
    return (
        8
        + math.prod(specs.state_shape) * specs.state_dtype.itemsize
        + math.prod(specs.scratch_ptrs_shape) * specs.scratch_ptrs_dtype.itemsize
    )


def register_source(store: HostStore, source: WeightSource, owned_entry_ids: list[int]) -> int:
    """Register `FileTensor` (deduplicated) or CPU `Tensor` (tracked in `owned_entry_ids`)."""
    if isinstance(source, FileTensor):
        return store._register_cached_file(source)
    entry_id = store._register(source)
    owned_entry_ids.append(entry_id)
    return entry_id


def unregister_entries(store: HostStore, entry_ids: Iterable[int]) -> None:
    """Best-effort unregister every unguarded `entry_id`, re-raising the first exception."""
    first_error: BaseException | None = None
    for entry_id in entry_ids:
        try:
            store._unregister(entry_id)
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def transfer_tensors(
    store: HostStore,
    entry_ids: Sequence[int],
    buffers: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    pointers: Sequence[int] | None = None,
    stage_callback: StageBatchCallback | None = None,
    on_ticket: OnTicketCallback | None = None,
) -> int:
    """Transfer `entry_ids` into `buffers` via MailboxStager, CPU host read, or batched GPU DMA."""
    if not entry_ids:
        return 0
    if stage_callback is not None:
        stage_callback(entry_ids, buffers, stream)
        return 0
    if device.type == "cpu" and store.runtime.backend != "fake":
        for entry_id, buffer in zip(entry_ids, buffers, strict=True):
            actual = store._raw.get_entry_bytes(entry_id)
            if actual != int(buffer.nbytes):
                raise ValueError(
                    f"Registered entry size ({actual}B) does not match destination buffer size ({int(buffer.nbytes)}B)."
                )
            if actual > 0:
                buffer.zero_()
                store._read_cpu_region((entry_id,), buffer, (0,))
        return 0
    resolved_pointers = pointers if pointers is not None else [int(buffer.data_ptr()) for buffer in buffers]
    ticket = store._transfer_batch_to_gpu(
        entry_ids,
        resolved_pointers,
        stream=stream,
        device=device,
    )
    if on_ticket is not None and ticket != 0:
        on_ticket(ticket, buffers)
    return ticket


class StreamPair:
    """Lazily initialized dedicated copy CUDA stream + fork event for one offloader."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._cuda: tuple[torch.cuda.Stream, torch.cuda.Event] | None = None

    @property
    def copy(self) -> torch.cuda.Stream | None:
        return None if self._cuda is None else self._cuda[0]

    def prepare_cuda(self) -> None:
        if self.device.type == "cuda" and self._cuda is None:
            with torch.cuda.device(self.device):
                self._cuda = (
                    torch.cuda.Stream(device=self.device),
                    torch.cuda.Event(enable_timing=False),
                )

    def get_compute_handle(self) -> int:
        return get_current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def get_copy_handle(self) -> int:
        return int(self._cuda[0].cuda_stream) if self._cuda is not None else 2

    def fork_copy_from_compute(self) -> torch.cuda.Stream | None:
        """Order `self.copy` after the current compute stream via the fork event."""
        if self._cuda is None:
            return None
        copy_stream, fork_event = self._cuda
        compute_stream = torch.cuda.current_stream(self.device)
        fork_event.record(compute_stream)
        copy_stream.wait_event(fork_event)
        return compute_stream

    def synchronize_all(self) -> None:
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.current_stream(self.device).synchronize()
                if self._cuda is not None:
                    self._cuda[0].synchronize()


def _validate_segmented_spans(
    spans: Sequence[tuple[int, int, int]], total_bytes: int, segment_bytes: int
) -> tuple[tuple[int, int, int], ...]:
    if segment_bytes <= 0 or segment_bytes % 4 != 0:
        raise ValueError(f"segment_bytes must be a positive multiple of 4; got {segment_bytes}.")
    active: list[tuple[int, int, int]] = []
    for entry_id, destination_offset, size_bytes in spans:
        if destination_offset < 0 or size_bytes < 0 or destination_offset + size_bytes > total_bytes:
            raise ValueError(
                f"Segmented slab span [{destination_offset}..{destination_offset + size_bytes}) "
                f"is out of bounds for slab size {total_bytes}B."
            )
        if size_bytes > 0:
            active.append((entry_id, destination_offset, size_bytes))
    return tuple(active)


class MailboxHandle:
    """Pairs 1-2 single-stream `HostMailbox` GPU handles with their Rust `MailboxStager` workers."""

    def __init__(
        self,
        runtime: GpuRuntime | None,
        device: torch.device,
        *,
        store: HostStore | None = None,
        max_entries: int = 64,
        max_slabs: int = 1,
        max_slab_bytes: Sequence[int],
        max_bounce_entries: int | None = None,
        enable_evict: bool = False,
        guard: EntryGuard | None = None,
        num_rings: int = 1,
    ) -> None:
        num_slots = 2
        self.runtime = runtime
        self.device = device
        self._guard = guard
        bounce_entry_bytes = sum(align_up(max(int(slab_bytes), 64), 64) for slab_bytes in max_slab_bytes)
        self.max_entries = compute_mailbox_max_entries(max_entries, entry_bytes=bounce_entry_bytes)
        self.max_slabs = int(max_slabs)
        self.specs = host_mailbox_specs(
            num_slots=num_slots,
            max_items=self.max_entries,
            max_slabs=self.max_slabs,
        )
        resolved_bounce = (
            self.max_entries if max_bounce_entries is None else max(1, min(self.max_entries, int(max_bounce_entries)))
        )
        raw_store = None if store is None else store._raw
        requested_rings = max(1, int(num_rings))
        slab_bytes_list = list(max_slab_bytes)

        self._rings: tuple[_MailboxRing, ...] = ()
        self._next_ring = 0
        self._vram_bytes = 0
        self._tag_map: dict[int, tuple[int, ...]] = {}
        self._segmented_tags: dict[tuple[tuple[tuple[int, int, int], ...], int, int], _SpanStage] = {}

        def _make_stager(device_id: int) -> _core.MailboxStager:
            assert runtime is not None
            return _core.MailboxStager(
                runtime._raw, num_slots, self.max_entries, self.max_slabs,
                slab_bytes_list, resolved_bounce, enable_evict, device_id, raw_store,
            )

        rings: list[_MailboxRing] = []
        try:
            if device.type == "cuda":
                with torch.inference_mode(False), enter_device_context(device):
                    for _ in range(requested_rings):
                        ring = self._open_cuda_ring(runtime, device, _make_stager, guard)
                        rings.append(ring)
                        if ring.stager is None:
                            # FakeTensorMode / torch.compile tracing: 1 handle suffices.
                            break
            elif device.type == "meta":
                with torch.inference_mode(False):
                    ring_pointer = torch.zeros((1,), dtype=torch.int64, device="meta")
                    rings.append(
                        _MailboxRing(None, HostMailbox(device=device, ring_ptr=ring_pointer, specs=self.specs), 0)
                    )
            elif device.type == "cpu" and runtime is not None and runtime.backend == "fake":
                for _ in range(requested_rings):
                    stager = _make_stager(0)
                    rings.append(_MailboxRing(stager, None, 0))
                    if guard is not None:
                        stager.retain((guard,))
        except BaseException:
            for ring in rings:
                if ring.stager is not None:
                    with contextlib.suppress(BaseException):
                        ring.stager.close()
            raise
        self._rings = tuple(rings)
        self._vram_bytes = sum(ring.vram_bytes for ring in self._rings)

    def _open_cuda_ring(
        self,
        runtime: GpuRuntime | None,
        device: torch.device,
        make_stager: Callable[[int], _core.MailboxStager],
        guard: EntryGuard | None,
    ) -> _MailboxRing:
        ring_pointer = torch.zeros((1,), dtype=torch.int64, device=device)
        if type(ring_pointer) is not torch.Tensor:
            # FakeTensorMode / torch.compile tracing: GPU handle without live worker thread.
            return _MailboxRing(
                None,
                HostMailbox(device=device, ring_ptr=ring_pointer, specs=self.specs),
                compute_mailbox_vram_bytes(self.max_entries, self.max_slabs),
            )
        if runtime is None:
            raise ValueError("Live CUDA/HIP MailboxHandle requires a GpuRuntime.")
        stager = make_stager(0 if device.index is None else int(device.index))
        try:
            pointer_u64 = stager.ring_device_pointer
            ring_pointer.fill_(pointer_u64 - (1 << 64) if pointer_u64 >= (1 << 63) else pointer_u64)
            mailbox = HostMailbox(device=device, ring_ptr=ring_pointer, specs=self.specs)
            keep: list[object] = [ring_pointer, mailbox.state, mailbox.scratch_ptrs]
            if guard is not None:
                keep.append(guard)
            stager.retain(keep)
            torch.cuda.current_stream(device).synchronize()
        except BaseException:
            with contextlib.suppress(BaseException):
                stager.close()
            raise
        vram_bytes = compute_allocated_device_bytes((ring_pointer, mailbox.state, mailbox.scratch_ptrs))
        return _MailboxRing(stager, mailbox, vram_bytes)

    @property
    def num_rings(self) -> int:
        return len(self._rings)

    @property
    def num_free_rings(self) -> int:
        return sum(1 for ring in self._rings if not ring.in_flight)

    @property
    def has_free_ring(self) -> bool:
        return any(not ring.in_flight for ring in self._rings)

    def open_pipeline(self) -> MailboxPipeline:
        return MailboxPipeline(self)

    @property
    def _keep_alive_ids(self) -> set[int]:
        return set().union(*(ring.keep_alive_ids for ring in self._rings))

    @property
    def is_open(self) -> bool:
        return bool(self._rings) and all(
            (ring.stager is not None and not ring.stager.is_closed)
            or (ring.stager is None and ring.mailbox is not None)
            for ring in self._rings
        )

    @property
    def stager(self) -> _core.MailboxStager | None:
        return self._rings[0].stager if self._rings else None

    @property
    def mailbox(self) -> HostMailbox | None:
        return self._rings[0].mailbox if self._rings else None

    @property
    def vram_bytes(self) -> int:
        return self._vram_bytes

    def _record_ring_tags(self, ring_tags: tuple[int, ...]) -> int:
        if not ring_tags or ring_tags[0] == 0:
            return 0
        self._tag_map[ring_tags[0]] = ring_tags
        return ring_tags[0]

    def _resolve_ring_tag(self, tag: int, ring_index: int) -> int:
        mapped = self._tag_map.get(tag) if tag != 0 else None
        return tag if mapped is None else mapped[ring_index]

    def register_weight_slabs(
        self,
        slabs: Sequence[Sequence[int] | Sequence[Sequence[tuple[int, int, int, int]]]],
        slab_slot_bytes: Sequence[int],
        keep_alive: Sequence[object] | None = None,
    ) -> int:
        return self._record_ring_tags(tuple(
            0 if r.stager is None else r.stager.register_weight_slabs(slabs, slab_slot_bytes, keep_alive)
            for r in self._rings
        ))

    def register_row_table(
        self,
        row_store: _core.RowStore,
        table_ids: Sequence[int],
        field_row_bytes: Sequence[int],
        keep_alive: Sequence[object] | None = None,
    ) -> int:
        return self._record_ring_tags(tuple(
            0 if r.stager is None else r.stager.register_row_table(row_store, table_ids, field_row_bytes, keep_alive)
            for r in self._rings
        ))

    def validate_status(self) -> None:
        for ring in self._rings:
            if ring.stager is not None:
                ring.stager.validate_status()

    def drain(self) -> None:
        """Synchronize GPU + worker post-`done_sequence` cleanup and verify no mailbox fault."""
        first_error: BaseException | None = None
        for ring in self._rings:
            try:
                if ring.stager is not None:
                    ring.stager.drain()
                mailbox = ring.mailbox
                if (
                    mailbox is not None
                    and type(mailbox.status) is torch.Tensor
                    and mailbox.status.device.type == "cuda"
                ):
                    status = int(mailbox.status.item())
                    if status != 0:
                        raise RuntimeError(f"HostMailbox is poisoned on GPU (status={status}).")
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _simulate_fetch_slabs(
        self,
        stager: _core.MailboxStager,
        slabs: Sequence[torch.Tensor],
        ids_int32: torch.Tensor,
        num_entries: int,
        tag: int,
    ) -> None:
        ids_list = [int(value) for value in ids_int32.tolist()]
        slab_bytes = [int(slab.shape[1]) for slab in slabs]
        slab_bases = [int(slab.data_ptr()) for slab in slabs]
        for offset in range(0, num_entries, self.max_entries):
            batch_size = min(self.max_entries, num_entries - offset)
            destination_pointers = [
                [base + (offset + step) * width for step in range(batch_size)]
                for base, width in zip(slab_bases, slab_bytes, strict=True)
            ]
            stager.simulate_gpu_exchange(
                tag,
                ids_list[offset : offset + batch_size],
                [],
                (),
                slab_bytes,
                destination_pointers,
                [],
            )

    def _record_keep_alive(self, ring: _MailboxRing, keep_alive: Sequence[object]) -> None:
        stager = ring.stager
        if stager is None or not keep_alive:
            return
        fresh = [item for item in keep_alive if id(item) not in ring.keep_alive_ids]
        if fresh:
            ring.keep_alive_ids.update(id(item) for item in fresh)
            stager.retain(fresh)

    def _acquire_free_ring(self) -> tuple[int, _MailboxRing]:
        num_rings = len(self._rings)
        for offset in range(num_rings):
            ring_index = (self._next_ring + offset) % num_rings
            ring = self._rings[ring_index]
            if not ring.in_flight:
                self._next_ring = (ring_index + 1) % num_rings
                return ring_index, ring
        raise RuntimeError("HostMailbox already has a pending non-blocking exchange in flight.")

    def _bind_pending(
        self, ring: _MailboxRing, finish: Callable[[], object]
    ) -> Callable[[], None]:
        ring.in_flight = True
        completed = False

        def _complete() -> None:
            nonlocal completed
            if completed:
                raise RuntimeError("Pending HostMailbox exchange has already completed.")
            completed = True
            try:
                finish()
            finally:
                ring.in_flight = False

        return _complete

    def _dispatch_stage(
        self,
        slabs: Sequence[torch.Tensor],
        plan: ExchangePlan | None,
        *,
        layout: SlabLayout | None = None,
        slot_start: int = 0,
        slice_range: tuple[int, int | None] = (0, None),
        tag: int = 0,
        keep_alive: Sequence[object] = (),
        is_async: bool = False,
        on_fake: Callable[[_core.MailboxStager, int], None] | None = None,
    ) -> Callable[[], None] | None:
        if not self._rings:
            return None
        ring_index, ring = self._acquire_free_ring()
        resolved_tag = self._resolve_ring_tag(tag, ring_index)
        if ring.mailbox is not None:
            assert plan is not None
            if keep_alive:
                self._record_keep_alive(ring, keep_alive)
            slice_start, slice_length = slice_range
            pending = cache_exchange_slabs_(
                slabs, ring.mailbox, plan=plan,
                slot_offsets=None if layout is None else layout.slot_offsets,
                slot_bytes=None if layout is None else layout.slot_bytes,
                item_bytes=None if layout is None else layout.item_bytes,
                slot_start=slot_start, slice_start=slice_start, slice_len=slice_length,
                tag=resolved_tag, non_blocking=is_async,
            )
            return self._bind_pending(ring, pending.complete_) if is_async and pending is not None else None
        stager = ring.stager
        if stager is None or on_fake is None:
            return None
        if not is_async:
            on_fake(stager, resolved_tag)
            return None
        return self._bind_pending(ring, lambda: on_fake(stager, resolved_tag))

    def stage_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        plan: ExchangePlan,
        *,
        layout: SlabLayout | None = None,
        slot_start: int = 0,
        slice_range: tuple[int, int | None] = (0, None),
        tag: int = 0,
        is_async: bool = False,
    ) -> Callable[[], None] | None:
        """Execute a live `HostMailbox` slab exchange on the next free ring."""
        return self._dispatch_stage(
            slabs, plan, layout=layout, slot_start=slot_start, slice_range=slice_range,
            tag=tag, is_async=is_async,
        )

    def fetch_slabs(
        self, slabs: Sequence[torch.Tensor], ids_int32: torch.Tensor, num_entries: int, tag: int,
        *, num_operations: torch.Tensor | None = None, keep_alive: Sequence[object] = (),
        is_async: bool = False,
    ) -> Callable[[], None] | None:
        """Fetch `num_entries` rows into `slabs` via live `HostMailbox` or `FakeGpuRuntime` CPU."""
        if is_async and num_entries > self.max_entries:
            raise ValueError(
                f"is_async fetch_slabs requires num_entries ({num_entries}) <= max_entries ({self.max_entries})."
            )
        resolved_num_ops = num_operations
        if resolved_num_ops is None and self.mailbox is not None:
            with torch.inference_mode(False):
                resolved_num_ops = torch.full((1,), num_entries, dtype=torch.int32, device=self.device)
        anchored = (
            (*keep_alive, ids_int32, resolved_num_ops)
            if keep_alive and resolved_num_ops is not None
            else keep_alive
        )
        plan = (
            ExchangePlan(num_ops=resolved_num_ops, fetch_items=ids_int32)
            if resolved_num_ops is not None
            else None
        )
        return self._dispatch_stage(
            slabs, plan, tag=tag, keep_alive=anchored, is_async=is_async,
            on_fake=lambda stager, ring_tag: self._simulate_fetch_slabs(
                stager, slabs, ids_int32, num_entries, ring_tag
            ),
        )

    def _get_or_register_segmented_stage(
        self,
        spans: tuple[tuple[int, int, int], ...],
        total_bytes: int,
        segment_bytes: int,
        *,
        capturing: bool,
    ) -> _SpanStage:
        key = (spans, total_bytes, segment_bytes)
        if (cached := self._segmented_tags.get(key)) is not None:
            return cached
        num_segments = (total_bytes + segment_bytes - 1) // segment_bytes
        slot_bytes = align_up(min(total_bytes, segment_bytes), 4)
        plan: list[list[tuple[int, int, int, int]]] = [[] for _ in range(num_segments)]
        for entry_id, destination_offset, size_bytes in spans:
            source_offset = 0
            while source_offset < size_bytes:
                position = destination_offset + source_offset
                segment_index, segment_offset = divmod(position, segment_bytes)
                segment_limit = min(segment_bytes, total_bytes - segment_index * segment_bytes)
                take = min(size_bytes - source_offset, segment_limit - segment_offset)
                plan[segment_index].append((entry_id, source_offset, segment_offset, take))
                source_offset += take

        with torch.inference_mode(False):
            ids = torch.arange(num_segments, dtype=torch.int32, device=self.device)
            num_operations = torch.full((1,), num_segments, dtype=torch.int32, device=self.device)
            slot_offsets = torch.arange(num_segments, dtype=torch.int64, device=self.device) * segment_bytes
            item_bytes = torch.full((num_segments,), segment_bytes, dtype=torch.int32, device=self.device)
            if (last_bytes := total_bytes - (num_segments - 1) * segment_bytes) != segment_bytes:
                item_bytes[-1:].fill_(last_bytes)
            tag = self.register_weight_slabs(
                [plan], [slot_bytes], (ids, num_operations, slot_offsets, item_bytes)
            )
        stage = _SpanStage(
            tag, ids, num_operations, slot_offsets, item_bytes, slot_bytes, segment_bytes, total_bytes
        )
        # Never cache capture-pool tensors across graphs/eager runs (their initializers only
        # execute when that specific CUDA Graph replays).
        if not capturing:
            self._segmented_tags[key] = stage
        return stage

    def _simulate_segment_batch(
        self,
        stager: _core.MailboxStager,
        slab_bytes: torch.Tensor,
        stage: _SpanStage,
        start: int,
        num_segments: int,
        tag: int,
    ) -> None:
        base, end = int(slab_bytes.data_ptr()), start + num_segments
        last_len = min(stage.segment_bytes, stage.total_bytes - (end - 1) * stage.segment_bytes)
        full_end = end - 1 if last_len < stage.slot_bytes else end
        if full_end > start:
            ptrs = [base + i * stage.segment_bytes for i in range(start, full_end)]
            stager.simulate_gpu_exchange(tag, list(range(start, full_end)), [], (), [stage.slot_bytes], [ptrs], [])
        if full_end < end:
            partial_ptr = base + full_end * stage.segment_bytes
            stager.simulate_gpu_exchange(tag, [full_end], [], (), [last_len], [[partial_ptr]], [])

    def plan_segmented_slab(
        self,
        slab_bytes: torch.Tensor,
        spans: Sequence[tuple[int, int, int]],
        segment_bytes: int,
        *,
        keep_alive: Sequence[object] = (),
        capturing: bool = False,
    ) -> list[Callable[[], Callable[[], None] | None]]:
        """Build balanced per-doorbell async segment-batch submitters for `(entry_id, offset, size_bytes)` spans."""
        total_bytes = int(slab_bytes.numel())
        active_spans = _validate_segmented_spans(spans, total_bytes, segment_bytes)
        if total_bytes == 0 or not active_spans or not self._rings:
            return []
        stage = self._get_or_register_segmented_stage(
            active_spans, total_bytes, segment_bytes, capturing=capturing
        )
        anchored = (slab_bytes, *keep_alive)
        plan = ExchangePlan(num_ops=stage.num_operations, fetch_items=stage.ids)
        layout = SlabLayout((stage.slot_offsets,), (stage.slot_bytes,), (stage.item_bytes,))
        num_segments = int(stage.ids.numel())
        num_batches = (num_segments + self.max_entries - 1) // self.max_entries
        batches: list[Callable[[], Callable[[], None] | None]] = []
        for batch_index in range(num_batches):
            start = (batch_index * num_segments) // num_batches
            batch_segments = ((batch_index + 1) * num_segments) // num_batches - start

            def _stage_batch(
                *, _start: int = start, _num_segments: int = batch_segments
            ) -> Callable[[], None] | None:
                return self._dispatch_stage(
                    (slab_bytes,), plan, layout=layout, slot_start=_start,
                    slice_range=(_start, _num_segments), tag=stage.tag, keep_alive=anchored,
                    is_async=True,
                    on_fake=lambda stager, ring_tag: self._simulate_segment_batch(
                        stager, slab_bytes, stage, _start, _num_segments, ring_tag
                    ),
                )

            batches.append(_stage_batch)
        return batches

    def fetch_segmented_slab(
        self, slab_bytes: torch.Tensor, spans: Sequence[tuple[int, int, int]], segment_bytes: int,
        *, keep_alive: Sequence[object] = (), capturing: bool = False,
    ) -> None:
        """Stage one or more `(entry_id, destination_offset, size_bytes)` spans into `slab_bytes`."""
        for stage_batch in self.plan_segmented_slab(
            slab_bytes, spans, segment_bytes, keep_alive=keep_alive, capturing=capturing
        ):
            if (pending := stage_batch()) is not None:
                pending()

    def fetch_segmented_tensor(
        self, entry_id: int, buffer: torch.Tensor, segment_bytes: int,
        *, keep_alive: Sequence[object] = (), capturing: bool = False,
    ) -> None:
        """Stage a full tensor `buffer` from `entry_id` in `segment_bytes` segments."""
        total_bytes = int(buffer.nbytes)
        if total_bytes == 0:
            return
        self.fetch_segmented_slab(
            buffer.reshape(-1).view(torch.uint8), ((entry_id, 0, total_bytes),), segment_bytes,
            keep_alive=(buffer, *keep_alive), capturing=capturing,
        )

    def close(self) -> None:
        rings = self._rings
        self._rings = ()
        first_error: BaseException | None = None
        try:
            for ring in rings:
                if ring.stager is None:
                    continue
                try:
                    ring.stager.close()
                except BaseException as error:
                    # Tier-1 leak-over-UAF: MailboxStager::close() leaked EntryReadLeases on GPU
                    # sync failure, so poison EntryGuard immediately to prevent unregister hangs.
                    if self._guard is not None:
                        self._guard.leak()
                    if first_error is None:
                        first_error = error
        finally:
            self._next_ring = 0
            self._vram_bytes = 0
            self._tag_map.clear()
            self._segmented_tags.clear()
        if first_error is not None:
            raise first_error
