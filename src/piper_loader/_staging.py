"""Internal host-to-GPU transfer, stream-pair, and `HostMailbox` staging helpers."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Sequence

import torch
from piper_kernels.cache import ExchangePlan, HostMailbox, cache_exchange_slabs_, host_mailbox_specs

from . import _core
from ._packing import align_up, compute_allocated_device_bytes
from .checkpoint import FileTensor, WeightSource
from .host_store import HostStore

StageBatchCallback = Callable[[Sequence[int], Sequence[torch.Tensor], int], None]
OnTicketCallback = Callable[[int, Sequence[torch.Tensor]], None]
EntryGuard = _core.EntryGuard
HostPrefetch = _core.HostPrefetch


def enter_device_context(
    device: torch.device, *, enabled: bool = True
) -> contextlib.AbstractContextManager[object]:
    """Activate `device` when it is a live CUDA/HIP device and `enabled` is true."""
    return (
        torch.cuda.device(device)
        if enabled and device.type == "cuda"
        else contextlib.nullcontext()
    )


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
    prefetch: HostPrefetch | None = None,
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
                    f"Registered entry size ({actual}B) does not match destination buffer "
                    f"size ({int(buffer.nbytes)}B)."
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
        prefetch=prefetch,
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


class MailboxHandle:
    """Pairs one single-stream `HostMailbox` GPU handle with its Rust `MailboxStager` worker."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        num_slots: int = 2,
        max_entries: int = 64,
        max_slabs: int = 1,
        max_slab_bytes: Sequence[int],
        max_bounce_entries: int | None = None,
        enable_evict: bool = False,
        guard: EntryGuard | None = None,
    ) -> None:
        self.store = store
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
            self.max_entries
            if max_bounce_entries is None
            else max(1, min(self.max_entries, int(max_bounce_entries)))
        )

        self._stager: _core.MailboxStager | None = None
        self._mailbox: HostMailbox | None = None
        self._vram_bytes = 0
        self._pending_fake = False

        if device.type == "cuda":
            with torch.inference_mode(False), enter_device_context(device):
                ring_pointer = torch.zeros((1,), dtype=torch.int64, device=device)
                is_live = type(ring_pointer) is torch.Tensor
                if is_live:
                    device_id = 0 if device.index is None else int(device.index)
                    stager = _core.MailboxStager(
                        store._raw,
                        num_slots,
                        self.max_entries,
                        self.max_slabs,
                        list(max_slab_bytes),
                        resolved_bounce,
                        enable_evict,
                        device_id,
                    )
                    try:
                        pointer_u64 = stager.ring_device_pointer
                        pointer_i64 = (
                            pointer_u64 - (1 << 64) if pointer_u64 >= (1 << 63) else pointer_u64
                        )
                        ring_pointer.fill_(pointer_i64)
                        mailbox = HostMailbox(
                            device=device, ring_ptr=ring_pointer, specs=self.specs
                        )
                        keep: list[object] = [ring_pointer, mailbox.state, mailbox.scratch_ptrs]
                        if guard is not None:
                            keep.append(guard)
                        stager.retain(keep)
                        torch.cuda.current_stream(device).synchronize()
                    except BaseException:
                        stager.close()
                        raise
                    self._stager = stager
                    self._mailbox = mailbox
                    self._vram_bytes = compute_allocated_device_bytes(
                        (ring_pointer, mailbox.state, mailbox.scratch_ptrs)
                    )
                else:
                    # FakeTensorMode / torch.compile tracing: GPU handle without live worker thread.
                    self._mailbox = HostMailbox(
                        device=device, ring_ptr=ring_pointer, specs=self.specs
                    )
                    self._vram_bytes = compute_mailbox_vram_bytes(self.max_entries, self.max_slabs)
        elif device.type == "meta":
            with torch.inference_mode(False):
                ring_pointer = torch.zeros((1,), dtype=torch.int64, device="meta")
                self._mailbox = HostMailbox(device=device, ring_ptr=ring_pointer, specs=self.specs)
        elif device.type == "cpu" and store.runtime.backend == "fake":
            stager = _core.MailboxStager(
                store._raw,
                num_slots,
                self.max_entries,
                self.max_slabs,
                list(max_slab_bytes),
                resolved_bounce,
                enable_evict,
                0,
            )
            if guard is not None:
                stager.retain((guard,))
            self._stager = stager

    @property
    def is_open(self) -> bool:
        return (self._stager is not None and not self._stager.is_closed) or (
            self._stager is None and self._mailbox is not None
        )

    @property
    def stager(self) -> _core.MailboxStager | None:
        return self._stager

    @property
    def mailbox(self) -> HostMailbox | None:
        return self._mailbox

    @property
    def vram_bytes(self) -> int:
        return self._vram_bytes

    def validate_status(self) -> None:
        if self._stager is not None:
            self._stager.validate_status()

    def drain(self) -> None:
        """Synchronize GPU + worker post-`done_sequence` cleanup and verify no mailbox fault."""
        if self._stager is not None:
            self._stager.drain()
        mailbox = self._mailbox
        if (
            mailbox is not None
            and type(mailbox.status) is torch.Tensor
            and mailbox.status.device.type == "cuda"
        ):
            status = int(mailbox.status.item())
            if status != 0:
                raise RuntimeError(f"HostMailbox is poisoned on GPU (status={status}).")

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

    def fetch_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        ids_int32: torch.Tensor,
        num_entries: int,
        tag: int,
        *,
        num_operations: torch.Tensor | None = None,
        keep_alive: Sequence[object] = (),
        non_blocking: bool = False,
    ) -> Callable[[], None] | None:
        """Fetch `num_entries` rows into `slabs` via live `HostMailbox` or `FakeGpuRuntime` CPU.

        When `non_blocking=True` (`num_entries <= max_entries`), rings the host doorbell on the
        current stream and returns a single-use completion callable that waits for host `ack_seq`
        and copies bounce data into `slabs` on the same stream.
        """
        if self._mailbox is not None:
            resolved_num_operations = (
                torch.full((1,), num_entries, dtype=torch.int32, device=self.device)
                if num_operations is None
                else num_operations
            )
            plan = ExchangePlan(num_ops=resolved_num_operations, fetch_items=ids_int32)
            pending = cache_exchange_slabs_(
                slabs, self._mailbox, plan=plan, tag=tag, non_blocking=non_blocking
            )
            if self._stager is not None and keep_alive:
                self._stager.retain((*keep_alive, ids_int32, resolved_num_operations))
            return None if pending is None else pending.complete_
        stager = self._stager
        if stager is None:
            return (lambda: None) if non_blocking else None
        if self._pending_fake:
            raise RuntimeError(
                "HostMailbox already has a pending non-blocking exchange in flight."
            )
        if not non_blocking:
            self._simulate_fetch_slabs(stager, slabs, ids_int32, num_entries, tag)
            return None
        if num_entries > self.max_entries:
            raise ValueError(
                f"non_blocking fetch_slabs requires num_entries ({num_entries}) <= "
                f"max_entries ({self.max_entries})."
            )
        self._pending_fake = True
        completed = False

        def _complete_fake() -> None:
            nonlocal completed
            if completed:
                raise RuntimeError("Pending fake HostMailbox exchange has already completed.")
            completed = True
            self._pending_fake = False
            self._simulate_fetch_slabs(stager, slabs, ids_int32, num_entries, tag)

        return _complete_fake

    def fetch_segmented_tensor(
        self,
        entry_id: int,
        buffer: torch.Tensor,
        segment_bytes: int,
        *,
        keep_alive: Sequence[object] = (),
    ) -> None:
        """Stage a full tensor `buffer` from `entry_id` in `segment_bytes` segments."""
        total_bytes = int(buffer.nbytes)
        if total_bytes == 0:
            return
        raw_bytes = buffer.reshape(-1).view(torch.uint8)
        full_segments, remaining = divmod(total_bytes, segment_bytes)
        stager = self._stager
        if full_segments > 0:
            slab = raw_bytes[: full_segments * segment_bytes].reshape(full_segments, segment_bytes)
            fetch_ids = torch.arange(full_segments, dtype=torch.int32, device=self.device)
            segments = [
                (entry_id, segment_index * segment_bytes, segment_bytes)
                for segment_index in range(full_segments)
            ]
            tag = (
                stager.register_segmented_batch(segment_bytes, segments, (buffer, slab, *keep_alive))
                if stager is not None
                else 0
            )
            self.fetch_slabs(
                (slab,), fetch_ids, full_segments, tag, keep_alive=(buffer, slab, *keep_alive)
            )
        if remaining > 0:
            source_offset = full_segments * segment_bytes
            fetch_id = torch.zeros((1,), dtype=torch.int32, device=self.device)
            padded = remaining if remaining % 4 == 0 else align_up(remaining, 16)
            tail_slab = (
                raw_bytes[source_offset:].reshape(1, remaining)
                if padded == remaining
                else torch.empty((1, padded), dtype=torch.uint8, device=self.device)
            )
            tag = (
                stager.register_segmented_batch(
                    padded, [(entry_id, source_offset, remaining)], (buffer, tail_slab, *keep_alive)
                )
                if stager is not None
                else 0
            )
            self.fetch_slabs(
                (tail_slab,), fetch_id, 1, tag, keep_alive=(buffer, tail_slab, *keep_alive)
            )
            if padded != remaining:
                raw_bytes[source_offset:].copy_(tail_slab[0, :remaining])

    def close(self) -> None:
        stager = self._stager
        try:
            if stager is not None:
                stager.close()
        except BaseException:
            # Tier-1 leak-over-UAF: MailboxStager::close() leaked EntryReadLeases on GPU sync
            # failure, so poison EntryGuard immediately to prevent future unregister deadlocks.
            if self._guard is not None:
                self._guard.leak()
            raise
        finally:
            self._stager = None
            self._mailbox = None
            self._vram_bytes = 0
            self._pending_fake = False
