"""Internal block-streaming layouts, buffer allocation, and async prefetch runner."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ._adapters import AdapterPlan
from ._packing import ParameterTarget, set_targets
from ._quantized import RegisteredQuantized, allocate_quantized_buffers
from ._staging import CancelFlag, EntryGuard
from .host_store import HostStore

_IDLE_PREFETCH_TIMEOUT = 5.0


@dataclass
class _PrefetchJob:
    store: HostStore | None
    guard: EntryGuard | None
    entry_ids: tuple[int, ...]
    pointers: tuple[int, ...]
    buffers: tuple[torch.Tensor, ...]
    stream: int
    device: torch.device
    cancel_flag: CancelFlag
    pending: PendingPrefetch | None


def _run_prefetch_job(job: _PrefetchJob) -> None:
    store, guard, buffers, pending = job.store, job.guard, job.buffers, job.pending
    # Clear job refs before running so deleting locals below drops every store/guard/buffer
    # reference BEFORE `pending.finish()` unblocks callers.
    job.store = job.guard = job.pending = None
    job.buffers = ()
    if store is None or guard is None or pending is None:
        return
    error: BaseException | None = None
    try:
        if not job.cancel_flag.is_cancelled:
            ticket = store._transfer_batch_to_gpu(
                job.entry_ids,
                job.pointers,
                stream=job.stream,
                device=job.device,
                cancel=job.cancel_flag,
            )
            if ticket != 0:
                guard.record_ticket(job.stream, ticket, buffers)
    except BaseException as exc:
        if job.cancel_flag.synchronize_failed:
            guard.leak(buffers)
        error = exc
    del store, guard, buffers
    pending.finish(error)


class PendingPrefetch:
    """Completion handle for one asynchronous background `HostStore` batch transfer."""

    def __init__(self, cancel_flag: CancelFlag) -> None:
        self._cancel_flag = cancel_flag
        self._done = threading.Event()
        self._error: BaseException | None = None

    @property
    def is_done(self) -> bool:
        return self._done.is_set()

    def finish(self, error: BaseException | None) -> None:
        self._error = error
        self._done.set()

    def wait(self) -> None:
        self._done.wait()
        if self._error is not None:
            raise self._error

    def cancel_and_wait(self) -> None:
        self._cancel_flag.cancel()
        self._done.wait()


class PrefetchRunner:
    """Lazy single-worker FIFO lane bound to one `BlockStreamer`'s `copy_stream`.

    Executes only GIL-released Rust `HostStore._transfer_batch_to_gpu` and lock-free
    `EntryGuard.record_ticket` (zero PyTorch ops on the background thread). Holds no reference
    to `BlockStreamer` or `ModelLoader`, preserving Tier-1 buffer and `EntryGuard` lifetimes
    even if `ModelLoader` is garbage-collected without `close()`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._jobs: deque[_PrefetchJob] = deque()
        self._active_cancel: CancelFlag | None = None
        self._closed = False
        self._thread: threading.Thread | None = None

    def _run_thread(self) -> None:
        while True:
            with self._lock:
                self._active_cancel = None
                while not self._jobs and not self._closed:
                    if not self._wake.wait(timeout=_IDLE_PREFETCH_TIMEOUT):
                        break
                if not self._jobs:
                    if self._thread is threading.current_thread():
                        self._thread = None
                    return
                job = self._jobs.popleft()
                self._active_cancel = job.cancel_flag
            _run_prefetch_job(job)
            del job

    def start(
        self,
        store: HostStore,
        guard: EntryGuard,
        entry_ids: Sequence[int],
        pointers: Sequence[int],
        buffers: Sequence[torch.Tensor],
        *,
        stream: int,
        device: torch.device,
    ) -> PendingPrefetch:
        cancel_flag = CancelFlag()
        pending = PendingPrefetch(cancel_flag)
        job = _PrefetchJob(
            store,
            guard,
            tuple(entry_ids),
            tuple(pointers),
            tuple(buffers),
            stream,
            device,
            cancel_flag,
            pending,
        )
        enqueued = False
        with self._lock:
            if not self._closed:
                if self._thread is None or not self._thread.is_alive():
                    thread = threading.Thread(
                        target=self._run_thread, name="piper-prefetch", daemon=True
                    )
                    try:
                        thread.start()
                    except RuntimeError:
                        thread = None
                    else:
                        self._thread = thread
                else:
                    thread = self._thread
                if thread is not None:
                    self._jobs.append(job)
                    self._wake.notify()
                    enqueued = True
        if not enqueued:
            _run_prefetch_job(job)
        return pending

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._active_cancel is not None:
                self._active_cancel.cancel()
            for job in self._jobs:
                job.cancel_flag.cancel()
            self._wake.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()


@dataclass
class BoundWeight:
    full_name: str
    relative_name: str
    targets: tuple[ParameterTarget, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    vram_bytes: int
    entry_ids: tuple[int, ...]
    owned_memory_entry_ids: tuple[int, ...] = ()
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass
class BlockSpec:
    block_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[BoundWeight, ...]
    flat_entry_ids: tuple[int, ...]
    vram_bytes: int


@dataclass
class PendingStage:
    key: tuple[int, int]
    prestaged: set[int]
    transfer: PendingPrefetch


@dataclass
class BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]]
    raw_pointers: tuple[int, ...]
    base_active_tensors: list[torch.Tensor | None]
    active_tensors: list[torch.Tensor]
    flat_raw_buffers: tuple[torch.Tensor, ...] = ()
    resident: tuple[int, int] | None = None
    pending: PendingStage | None = None
    in_use: bool = False
    last_use: int = 0
    has_reader: bool = False
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None

    def has_key(self, key: tuple[int, int]) -> bool:
        return (self.pending is None and self.resident == key) or (
            self.pending is not None and self.pending.key == key
        )


def unwrap_module(module: nn.Module) -> nn.Module:
    current = module
    while isinstance(original := getattr(current, "_orig_mod", None), nn.Module):
        current = original
    return current


def build_placeholder_meta(weight: BoundWeight) -> torch.Tensor:
    return torch.empty(weight.placeholder_shape, dtype=weight.placeholder_dtype, device="meta")


def restore_block_meta(block: BlockSpec) -> None:
    with torch.inference_mode(False):
        for weight in block.weights:
            set_targets(weight.targets, build_placeholder_meta(weight))


def allocate_base_weight(
    weight: BoundWeight, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if weight.quantized is not None:
        raw_map, active = allocate_quantized_buffers(weight.quantized, device)
        raws = tuple(raw_map[name] for name in weight.quantized.slot_names)
        return raws, active
    if weight.is_meta:
        return (), torch.empty(weight.shape, dtype=weight.dtype, device="meta")
    buffer = torch.empty(weight.shape, dtype=weight.dtype, device=device)
    return (buffer,), buffer


def allocate_stream_buffer(block: BlockSpec, device: torch.device) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    flat_raw_buffers: list[torch.Tensor] = []
    raw_pointers: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for weight in block.weights:
            raws, active = allocate_base_weight(weight, device)
            raw_by_weight.append(raws)
            flat_raw_buffers.extend(raws)
            raw_pointers.extend(int(tensor.data_ptr()) for tensor in raws)
            base_active_tensors.append(active)
            active_tensors.append(active)
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            ready_event = torch.cuda.Event(enable_timing=False)
            reader_event = torch.cuda.Event(enable_timing=False)
    return BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_pointers=tuple(raw_pointers),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
        flat_raw_buffers=tuple(flat_raw_buffers),
        ready_event=ready_event,
        reader_event=reader_event,
    )


def pick_idle_buffer(
    buffers: Sequence[BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> BlockBuffer | None:
    best_lru: BlockBuffer | None = None
    best_pending: BlockBuffer | None = None
    for buffer in buffers:
        if buffer.in_use or id(buffer) in exclude:
            continue
        if buffer.pending is not None:
            if best_pending is None or buffer.last_use < best_pending.last_use:
                best_pending = buffer
            continue
        if buffer.resident is None:
            return buffer
        if best_lru is None or buffer.last_use < best_lru.last_use:
            best_lru = buffer
    return best_lru if best_lru is not None else best_pending


def build_stage_batch(
    block: BlockSpec, buffer: BlockBuffer, plan: AdapterPlan
) -> tuple[Sequence[int], Sequence[int], set[int]]:
    if not plan.per_parameter:
        return block.flat_entry_ids, buffer.raw_pointers, set()
    entry_ids: list[int] = []
    pointers: list[int] = []
    prestaged: set[int] = set()
    changed = False
    for index, weight in enumerate(block.weights):
        raws = buffer.raw_by_weight[index]
        if not raws:
            continue
        parameter_plan = plan.per_parameter.get(weight.full_name)
        if parameter_plan is not None and parameter_plan.value is not None:
            assert parameter_plan.value.entry_id is not None
            assert len(raws) == 1
            entry_ids.append(parameter_plan.value.entry_id)
            pointers.append(int(raws[0].data_ptr()))
            prestaged.add(index)
            changed = True
        else:
            for entry_id, raw_buffer in zip(weight.entry_ids, raws, strict=True):
                entry_ids.append(entry_id)
                pointers.append(int(raw_buffer.data_ptr()))
    if not changed:
        return block.flat_entry_ids, buffer.raw_pointers, set()
    return entry_ids, pointers, prestaged


def install_buffer(block: BlockSpec, buffer: BlockBuffer) -> None:
    for weight, tensor in zip(block.weights, buffer.active_tensors, strict=True):
        set_targets(weight.targets, tensor)


def record_ticket(
    guard: EntryGuard,
    stream: int,
    ticket: int,
    keep_alive: Sequence[object] | None = None,
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)
