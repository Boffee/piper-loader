"""Internal host-to-GPU transfer, stream-pair, and `HostMailbox` staging helpers."""

from __future__ import annotations

import contextlib
import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial

import torch
from piper_kernels.cache import (
    ExchangePlan,
    HostMailbox,
    cache_exchange_slabs_,
    host_mailbox_specs,
)

from . import _core
from ._packing import (
    align_up,
    compute_allocated_device_bytes,
    require_nonnegative_int,
    run_best_effort,
    with_error_suppressed,
)
from .checkpoint import FileTensor, WeightSource
from .host_store import GpuRuntime, HostStore, resolve_device

EntryGuard = _core.EntryGuard

_I64_SIGN_BIT = 1 << 63
_U64_MODULUS = 1 << 64

_MAILBOX_MIN_ENTRIES = 16
_MAILBOX_BASE_MAX_ENTRIES = 256
MAILBOX_MAX_ENTRIES = 2048
_MAILBOX_BOUNCE_BUDGET_BYTES = 20 * 1024 * 1024


def pack_u64_to_i64(pointer: int) -> int:
    """Pack an unsigned 64-bit pointer into signed int64 without losing bit 63."""
    return pointer - _U64_MODULUS if pointer >= _I64_SIGN_BIT else pointer


@dataclass(frozen=True)
class SlabLayout:
    slot_offsets: Sequence[torch.Tensor | None] | None = None
    slot_bytes: Sequence[int] | None = None
    item_bytes: Sequence[torch.Tensor | None] | None = None


@dataclass(frozen=True)
class _SegmentControl:
    ids: torch.Tensor
    num_operations: torch.Tensor
    slot_offsets: torch.Tensor
    item_bytes: torch.Tensor
    slot_bytes: int
    segment_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class SegmentedStage:
    """Pre-registered segmented `HostMailbox` transfer target reusable across eager and captured steps."""

    tag: int
    control: _SegmentControl
    plan: ExchangePlan
    layout: SlabLayout


@dataclass(eq=False)
class _MailboxRing:
    stager: _core.MailboxStager | None
    mailbox: HostMailbox | None
    vram_bytes: int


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


def is_current_stream_capturing(runtime: GpuRuntime | None, device: torch.device) -> bool:
    """Return True when `device`'s current stream (or `FakeGpuRuntime`) is recording a CUDA/HIP Graph."""
    if runtime is None:
        return False
    if device.type == "cuda":
        with enter_device_context(device):
            return runtime.is_stream_capturing(get_current_stream_handle(device))
    if device.type == "cpu" and runtime.backend == "fake":
        return runtime.is_stream_capturing(0)
    return False


def can_use_mailbox(store: HostStore, device: torch.device) -> bool:
    """Return True when `device` + `store` back offload transfers with a `MailboxStager`."""
    return device.type == "cuda" or (device.type == "cpu" and store.runtime.backend == "fake")


class EagerStreamTracker:
    """Serialize alternating eager CUDA/HIP streams onto one `HostMailbox` (zero events in capture)."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._stream_handle: int | None = None
        self._done_event: torch.cuda.Event | None = None

    def enter(self, *, capturing: bool) -> torch.cuda.Stream | None:
        if self._device.type != "cuda":
            return None
        stream = torch.cuda.current_stream(self._device)
        if (
            not capturing
            and self._stream_handle is not None
            and self._stream_handle != int(stream.cuda_stream)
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
                self._stream_handle = int(stream.cuda_stream)


def compute_mailbox_max_entries(
    requested: int,
    *,
    entry_bytes: int | None = None,
    bounce_budget_bytes: int = _MAILBOX_BOUNCE_BUDGET_BYTES,
    num_rings: int = 1,
    enable_evict: bool = False,
) -> int:
    """Round `requested` up to a valid `HostMailbox` power-of-two capacity in `[16, 2048]`.

    Clamps both up (up to 2048 for small entries) and down (down to 16 for large entries)
    by `bounce_budget_bytes // (align_up(max(entry_bytes, 64), 64) * num_rings * (2 if enable_evict else 1))`
    to bound coherent mapped bounce RAM.
    """
    limit = _MAILBOX_BASE_MAX_ENTRIES
    if entry_bytes is not None:
        per_entry_bytes = (
            align_up(max(int(entry_bytes), 64), 64) * max(1, int(num_rings)) * (2 if enable_evict else 1)
        )
        budget_slots = max(1, bounce_budget_bytes // per_entry_bytes)
        limit = max(_MAILBOX_MIN_ENTRIES, min(MAILBOX_MAX_ENTRIES, 1 << (budget_slots.bit_length() - 1)))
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
    run_best_effort(partial(store._unregister, entry_id) for entry_id in entry_ids)


def _validate_raw_destination_tensor(
    tensor: torch.Tensor,
    *,
    expected_device: torch.device,
    label: str,
    require_uint8: bool = False,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor; got {type(tensor).__name__}.")
    if tensor.device != expected_device:
        raise ValueError(f"{label} must live on {expected_device}; got {tensor.device}.")
    if require_uint8 and tensor.dtype is not torch.uint8:
        raise ValueError(f"{label} must have dtype torch.uint8; got {tensor.dtype}.")
    if tensor.requires_grad:
        raise ValueError(f"{label} must not require gradients.")
    if not tensor.is_contiguous():
        raise ValueError(f"{label} must be contiguous.")
    nbytes = int(tensor.nbytes)
    if nbytes > 0 and tensor.storage_offset() * tensor.element_size() + nbytes > tensor.untyped_storage().nbytes():
        raise ValueError(f"{label} exceeds backing storage size.")


def transfer_tensors(
    store: HostStore,
    entry_ids: Sequence[int],
    buffers: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    pointers: Sequence[int] | None = None,
    guard: EntryGuard | None = None,
    keep_alive: Sequence[object] | None = None,
    synchronize: bool = False,
    pinned_only: bool = False,
) -> int | None:
    """Transfer `entry_ids` into `buffers` via CPU host read or fused batched GPU DMA."""
    if len(entry_ids) != len(buffers):
        raise ValueError(f"entry_ids length ({len(entry_ids)}) != buffers length ({len(buffers)}).")
    if not entry_ids:
        return 0
    expected_device = resolve_device(device)
    if pointers is not None and len(pointers) != len(buffers):
        raise ValueError(f"pointers length ({len(pointers)}) != buffers length ({len(buffers)}).")
    is_plain_cpu = expected_device.type == "cpu" and store.runtime.backend != "fake"
    if is_plain_cpu and pinned_only:
        return None
    resolved_pointers: list[int] = []
    for index, (entry_id, buffer) in enumerate(zip(entry_ids, buffers, strict=True)):
        _validate_raw_destination_tensor(buffer, expected_device=expected_device, label="transfer_tensors destination")
        actual = store._raw.get_entry_bytes(entry_id)
        if actual != int(buffer.nbytes):
            raise ValueError(
                f"Registered entry size ({actual}B) does not match destination buffer size ({int(buffer.nbytes)}B)."
            )
        if not is_plain_cpu:
            buffer_pointer = int(buffer.data_ptr())
            if pointers is not None and int(pointers[index]) != buffer_pointer:
                raise ValueError("transfer_tensors pointer does not match destination buffer address.")
            resolved_pointers.append(buffer_pointer)
    if is_plain_cpu:
        for entry_id, buffer in zip(entry_ids, buffers, strict=True):
            if int(buffer.nbytes) > 0:
                buffer.zero_()
                store._read_cpu_region((entry_id,), buffer, (0,))
        return 0
    resolved_keep_alive = buffers if (guard is not None and keep_alive is None) else keep_alive
    return store._transfer_batch_to_gpu(
        entry_ids,
        resolved_pointers,
        stream=stream,
        device=expected_device,
        pinned_only=pinned_only,
        guard=guard,
        keep_alive=resolved_keep_alive,
        synchronize=synchronize,
    )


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
        requested_rings = max(1, int(num_rings))
        bounce_entry_bytes = sum(align_up(max(int(slab_bytes), 64), 64) for slab_bytes in max_slab_bytes)
        self.max_entries = compute_mailbox_max_entries(
            max_entries,
            entry_bytes=bounce_entry_bytes,
            num_rings=requested_rings,
            enable_evict=enable_evict,
        )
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
        slab_bytes_list = list(max_slab_bytes)

        self._rings: tuple[_MailboxRing, ...] = ()
        self._in_flight: deque[tuple[_MailboxRing, Callable[[], object]]] = deque()
        self._next_ring = 0
        self._vram_bytes = 0
        self._tag_map: dict[int, tuple[int, ...]] = {}
        self._segment_controls: dict[tuple[int, int], _SegmentControl] = {}
        self._segmented_stages: dict[tuple[tuple[tuple[int, int, int], ...], int, int], SegmentedStage] = {}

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
            ring_pointer.fill_(pack_u64_to_i64(stager.ring_device_pointer))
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
        return len(self._rings) - len(self._in_flight)

    @property
    def can_pipeline(self) -> bool:
        return len(self._rings) >= 2

    @property
    def has_pending(self) -> bool:
        return bool(self._in_flight)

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

    def register_keep_alive(self, keep_alive: Sequence[object]) -> None:
        """Retain `keep_alive` on every live `MailboxStager` ring (deduplicated in Rust)."""
        if not keep_alive:
            return
        for ring in self._rings:
            if ring.stager is not None:
                ring.stager.retain(keep_alive)

    def _record_ring_tags(self, ring_tags: tuple[int, ...]) -> int:
        if not ring_tags or ring_tags[0] == 0:
            return 0
        self._tag_map[ring_tags[0]] = ring_tags
        return ring_tags[0]

    def _resolve_ring_tag(self, tag: int, ring_index: int) -> int:
        if len(self._rings) == 1 or tag == 0:
            return tag
        mapped = self._tag_map.get(tag)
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

    def finish_next(self) -> bool:
        """Complete the oldest pending non-blocking exchange in FIFO order."""
        if not self._in_flight:
            return False
        _, finish = self._in_flight.popleft()
        finish()
        return True

    def drain_pending(self, *, exception_active: bool = False) -> None:
        """Complete every pending non-blocking exchange in FIFO order, preserving the first error."""

        def _iter_pending() -> Iterator[Callable[[], object]]:
            while self._in_flight:
                yield self._in_flight.popleft()[1]

        with with_error_suppressed(exception_active):
            run_best_effort(_iter_pending())

    def drain(self) -> None:
        """Complete pending async exchanges, synchronize GPU + worker cleanup, and check faults."""
        failed_rings: set[int] = set()
        steps: list[Callable[[], object]] = []
        while self._in_flight:
            ring, finish = self._in_flight.popleft()

            def _complete(
                _ring: _MailboxRing = ring,
                _finish: Callable[[], object] = finish,
            ) -> None:
                try:
                    with torch.inference_mode(False), enter_device_context(self.device):
                        _finish()
                except BaseException:
                    failed_rings.add(id(_ring))
                    raise

            steps.append(_complete)
        for ring in self._rings:
            if ring.stager is not None:
                stager = ring.stager

                def _drain_ring(
                    _ring: _MailboxRing = ring,
                    _stager: _core.MailboxStager = stager,
                ) -> None:
                    if id(_ring) in failed_rings:
                        _stager.validate_status()
                    else:
                        _stager.drain()

                steps.append(_drain_ring)
        run_best_effort(steps)

    def _validate_fetch_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        ids_int32: torch.Tensor,
        num_entries: int,
        *,
        expected_device: torch.device,
    ) -> int:
        count = require_nonnegative_int(num_entries, "num_entries")
        if not isinstance(ids_int32, torch.Tensor):
            raise TypeError(f"ids_int32 must be a torch.Tensor; got {type(ids_int32).__name__}.")
        if ids_int32.device != expected_device:
            raise ValueError(f"ids_int32 must live on {expected_device}; got {ids_int32.device}.")
        if ids_int32.dtype is not torch.int32:
            raise ValueError(f"ids_int32 must have dtype torch.int32; got {ids_int32.dtype}.")
        if int(ids_int32.numel()) < count:
            raise ValueError(f"ids_int32 length ({int(ids_int32.numel())}) < num_entries ({count}).")
        if not slabs or len(slabs) > self.max_slabs:
            raise ValueError(f"Expected 1..{self.max_slabs} destination slabs; got {len(slabs)}.")
        for slab in slabs:
            _validate_raw_destination_tensor(
                slab,
                expected_device=expected_device,
                label="fetch_slabs destination slab",
                require_uint8=True,
            )
            if slab.ndim != 2:
                raise ValueError(f"fetch_slabs destination slab must be 2-D; got shape {tuple(slab.shape)}.")
            if count > int(slab.shape[0]):
                raise ValueError(
                    f"fetch_slabs num_entries ({count}) exceeds destination slab rows ({int(slab.shape[0])})."
                )
        return count

    def _simulate_fetch_slabs(
        self,
        stager: _core.MailboxStager,
        slabs: Sequence[torch.Tensor],
        ids_int32: torch.Tensor,
        num_entries: int,
        tag: int,
    ) -> None:
        count = self._validate_fetch_slabs(slabs, ids_int32, num_entries, expected_device=torch.device("cpu"))
        if count == 0:
            return
        ids_list = [int(value) for value in ids_int32.reshape(-1)[:count].tolist()]
        slab_bytes = [int(slab.shape[1]) for slab in slabs]
        slab_bases = [int(slab.data_ptr()) for slab in slabs]
        for offset in range(0, count, self.max_entries):
            batch_size = min(self.max_entries, count - offset)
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

    def _acquire_free_ring(self) -> tuple[int, _MailboxRing]:
        num_rings = len(self._rings)
        if num_rings == 1:
            if self._in_flight:
                raise RuntimeError("HostMailbox already has a pending non-blocking exchange in flight.")
            return 0, self._rings[0]
        for offset in range(num_rings):
            ring_index = (self._next_ring + offset) % num_rings
            ring = self._rings[ring_index]
            if not any(in_flight_ring is ring for in_flight_ring, _ in self._in_flight):
                self._next_ring = (ring_index + 1) % num_rings
                return ring_index, ring
        raise RuntimeError("HostMailbox already has a pending non-blocking exchange in flight.")

    def _dispatch_stage(
        self,
        slabs: Sequence[torch.Tensor],
        plan: ExchangePlan | None,
        *,
        layout: SlabLayout | None = None,
        put_sources: Sequence[torch.Tensor] | None = None,
        slot_start: int = 0,
        slice_range: tuple[int, int | None] = (0, None),
        tag: int = 0,
        keep_alive: Sequence[object] = (),
        is_async: bool = False,
        on_fake: Callable[[_core.MailboxStager, int], None] | None = None,
    ) -> None:
        if not self._rings:
            return
        if not is_async and self._in_flight:
            raise RuntimeError("HostMailbox already has a pending non-blocking exchange in flight.")
        ring_index, ring = self._acquire_free_ring()
        resolved_tag = self._resolve_ring_tag(tag, ring_index)
        if ring.mailbox is not None:
            assert plan is not None
            if keep_alive and ring.stager is not None:
                ring.stager.retain(keep_alive)
            slice_start, slice_length = slice_range
            pending = cache_exchange_slabs_(
                slabs,
                ring.mailbox,
                plan=plan,
                put_sources=put_sources,
                slot_offsets=None if layout is None else layout.slot_offsets,
                slot_bytes=None if layout is None else layout.slot_bytes,
                item_bytes=None if layout is None else layout.item_bytes,
                slot_start=slot_start,
                slice_start=slice_start,
                slice_len=slice_length,
                tag=resolved_tag,
                non_blocking=is_async,
            )
            if is_async and pending is not None:
                self._in_flight.append((ring, pending.complete_))
            return
        stager = ring.stager
        if stager is None or on_fake is None:
            return
        if not is_async:
            on_fake(stager, resolved_tag)
            return
        self._in_flight.append((ring, lambda: on_fake(stager, resolved_tag)))

    def stage_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        plan: ExchangePlan,
        *,
        layout: SlabLayout | None = None,
        put_sources: Sequence[torch.Tensor] | None = None,
        slot_start: int = 0,
        slice_range: tuple[int, int | None] = (0, None),
        tag: int = 0,
        is_async: bool = False,
        validate_status: bool = True,
    ) -> None:
        """Execute a live `HostMailbox` slab exchange on the next free ring."""
        if validate_status and not torch.compiler.is_compiling():
            self.validate_status()
        self._dispatch_stage(
            slabs,
            plan,
            layout=layout,
            put_sources=put_sources,
            slot_start=slot_start,
            slice_range=slice_range,
            tag=tag,
            is_async=is_async,
        )

    def fetch_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        ids_int32: torch.Tensor,
        num_entries: int,
        tag: int,
        *,
        num_operations: torch.Tensor | None = None,
        keep_alive: Sequence[object] = (),
        is_async: bool = False,
    ) -> None:
        """Fetch `num_entries` rows into `slabs` via live `HostMailbox` or `FakeGpuRuntime` CPU."""
        requested_count = require_nonnegative_int(num_entries, "num_entries")
        if is_async and requested_count > self.max_entries:
            raise ValueError(
                f"is_async fetch_slabs requires num_entries ({requested_count}) <= max_entries ({self.max_entries})."
            )
        count = self._validate_fetch_slabs(slabs, ids_int32, requested_count, expected_device=self.device)
        resolved_num_ops = num_operations
        if resolved_num_ops is None and self.mailbox is not None:
            with torch.inference_mode(False):
                resolved_num_ops = torch.full((1,), count, dtype=torch.int32, device=self.device)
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
        self._dispatch_stage(
            slabs,
            plan,
            tag=tag,
            keep_alive=anchored,
            is_async=is_async,
            on_fake=lambda stager, ring_tag: self._simulate_fetch_slabs(
                stager, slabs, ids_int32, count, ring_tag
            ),
        )

    def _get_or_create_segment_control(self, total_bytes: int, segment_bytes: int) -> _SegmentControl:
        key = (total_bytes, segment_bytes)
        if (control := self._segment_controls.get(key)) is not None:
            return control
        num_segments = (total_bytes + segment_bytes - 1) // segment_bytes
        slot_bytes = align_up(min(total_bytes, segment_bytes), 4)
        with torch.inference_mode(False), enter_device_context(self.device):
            ids = torch.arange(num_segments, dtype=torch.int32, device=self.device)
            num_operations = torch.full((1,), num_segments, dtype=torch.int32, device=self.device)
            slot_offsets = torch.arange(num_segments, dtype=torch.int64, device=self.device) * segment_bytes
            item_bytes = torch.full((num_segments,), segment_bytes, dtype=torch.int32, device=self.device)
            if (last_bytes := total_bytes - (num_segments - 1) * segment_bytes) != segment_bytes:
                item_bytes[-1:].fill_(last_bytes)
        control = _SegmentControl(ids, num_operations, slot_offsets, item_bytes, slot_bytes, segment_bytes, total_bytes)
        self._segment_controls[key] = control
        return control

    def register_segmented_stage(
        self,
        spans: Sequence[tuple[int, int, int]],
        total_bytes: int,
        segment_bytes: int,
        *,
        keep_alive: Sequence[object] = (),
    ) -> SegmentedStage | None:
        """Pre-allocate control tensors and register one segmented target eagerly at step boundaries."""
        active_spans = _validate_segmented_spans(spans, total_bytes, segment_bytes)
        if total_bytes == 0 or not active_spans or not self._rings:
            return None
        cache_key = (active_spans, total_bytes, segment_bytes)
        if (cached := self._segmented_stages.get(cache_key)) is not None:
            self.register_keep_alive(keep_alive)
            return cached

        control = self._get_or_create_segment_control(total_bytes, segment_bytes)
        num_segments = int(control.ids.numel())
        segment_plan: list[list[tuple[int, int, int, int]]] = [[] for _ in range(num_segments)]
        for entry_id, destination_offset, size_bytes in active_spans:
            source_offset = 0
            while source_offset < size_bytes:
                position = destination_offset + source_offset
                segment_index, segment_offset = divmod(position, segment_bytes)
                segment_limit = min(segment_bytes, total_bytes - segment_index * segment_bytes)
                take = min(size_bytes - source_offset, segment_limit - segment_offset)
                segment_plan[segment_index].append((entry_id, source_offset, segment_offset, take))
                source_offset += take

        tag = self.register_weight_slabs(
            [segment_plan],
            [control.slot_bytes],
            (control.ids, control.num_operations, control.slot_offsets, control.item_bytes, *keep_alive),
        )
        stage = SegmentedStage(
            tag=tag,
            control=control,
            plan=ExchangePlan(num_ops=control.num_operations, fetch_items=control.ids),
            layout=SlabLayout((control.slot_offsets,), (control.slot_bytes,), (control.item_bytes,)),
        )
        self._segmented_stages[cache_key] = stage
        return stage

    def _validate_segmented_destination(
        self,
        slab_bytes: torch.Tensor,
        control: _SegmentControl,
        *,
        expected_device: torch.device,
    ) -> None:
        _validate_raw_destination_tensor(
            slab_bytes,
            expected_device=expected_device,
            label="Destination slab",
            require_uint8=True,
        )
        if int(slab_bytes.nbytes) != control.total_bytes:
            raise ValueError(
                f"Destination slab size ({int(slab_bytes.nbytes)}B) != registered stage size ({control.total_bytes}B)."
            )

    def _simulate_segment_batch(
        self,
        stager: _core.MailboxStager,
        slab_bytes: torch.Tensor,
        control: _SegmentControl,
        start: int,
        num_segments: int,
        tag: int,
    ) -> None:
        self._validate_segmented_destination(slab_bytes, control, expected_device=torch.device("cpu"))
        total_segments = int(control.ids.numel())
        if start < 0 or num_segments < 0 or start + num_segments > total_segments:
            raise ValueError(
                f"Segment range [{start}..{start + num_segments}) out of bounds for {total_segments} segments."
            )
        if num_segments == 0:
            return
        base, end = int(slab_bytes.data_ptr()), start + num_segments
        last_len = min(control.segment_bytes, control.total_bytes - (end - 1) * control.segment_bytes)
        full_end = end - 1 if last_len < control.slot_bytes else end
        if full_end > start:
            ptrs = [base + i * control.segment_bytes for i in range(start, full_end)]
            stager.simulate_gpu_exchange(tag, list(range(start, full_end)), [], (), [control.slot_bytes], [ptrs], [])
        if full_end < end:
            partial_ptr = base + full_end * control.segment_bytes
            stager.simulate_gpu_exchange(tag, [full_end], [], (), [last_len], [[partial_ptr]], [])

    def fetch_segmented_stage(
        self,
        stage: SegmentedStage,
        slab_bytes: torch.Tensor,
        *,
        keep_alive: Sequence[object] = (),
    ) -> None:
        """Execute a pre-registered `SegmentedStage` into `slab_bytes` with zero allocations/tag growth."""
        if not self._rings:
            return
        control = stage.control
        self._validate_segmented_destination(slab_bytes, control, expected_device=self.device)
        num_segments = int(control.ids.numel())
        for start in range(0, num_segments, self.max_entries):
            batch_segments = min(self.max_entries, num_segments - start)
            self._dispatch_stage(
                (slab_bytes,),
                stage.plan,
                layout=stage.layout,
                slot_start=start,
                slice_range=(start, batch_segments),
                tag=stage.tag,
                keep_alive=keep_alive,
                is_async=False,
                on_fake=lambda stager, ring_tag, _s=start, _n=batch_segments: self._simulate_segment_batch(
                    stager, slab_bytes, control, _s, _n, ring_tag
                ),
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
                except BaseException as error:  # noqa: BLE001 - leak-over-UAF close across all rings
                    # Tier-1 leak-over-UAF: MailboxStager::close() leaked EntryReadLeases on GPU
                    # sync failure, so poison EntryGuard immediately to prevent unregister hangs.
                    if self._guard is not None:
                        self._guard.leak()
                    if first_error is None:
                        first_error = error
        finally:
            self._in_flight.clear()
            self._next_ring = 0
            self._vram_bytes = 0
            self._tag_map.clear()
            self._segment_controls.clear()
            self._segmented_stages.clear()
        if first_error is not None:
            raise first_error
