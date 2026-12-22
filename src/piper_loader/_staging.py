"""Internal host-to-GPU transfer, stream-pair, and `HostMailbox` staging helpers."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterable, Sequence

import torch
from piper_kernels.cache import HostMailbox, cache_exchange_slabs_, host_mailbox_specs

from . import _core
from ._packing import align_up, allocated_device_bytes
from .checkpoint import FileTensor, WeightSource
from .host_store import HostStore

StageBatchFn = Callable[[Sequence[int], Sequence[torch.Tensor], int], None]
OnTicketFn = Callable[[int, Sequence[torch.Tensor]], None]
EntryGuard = _core.EntryGuard


def device_ctx(
    device: torch.device, *, enabled: bool = True
) -> contextlib.AbstractContextManager[object]:
    """Activate `device` when it is a live CUDA/HIP device and `enabled` is true."""
    return torch.cuda.device(device) if enabled and device.type == "cuda" else contextlib.nullcontext()


def current_stream_handle(device: torch.device) -> int:
    """Return opaque CUDA/HIP stream pointer (`0` for CPU/fake devices)."""
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def uses_mailbox(store: HostStore, device: torch.device) -> bool:
    """Return True when `device` + `store` back offload transfers with a `MailboxStager`."""
    return device.type == "cuda" or (device.type == "cpu" and store.runtime.backend == "fake")


def mailbox_max_items(requested: int) -> int:
    """Round `requested` up to a valid `HostMailbox` power-of-two `max_items` in `[16, 256]`."""
    clamped = max(16, min(256, int(requested)))
    return 1 << (clamped - 1).bit_length()


def mailbox_vram_bytes(max_items: int, max_slabs: int) -> int:
    """Return exact GPU control-tensor VRAM bytes for one `HostMailbox`."""
    specs = host_mailbox_specs(num_slots=2, max_items=max_items, max_slabs=max_slabs)
    return (
        8
        + math.prod(specs.state_shape) * specs.state_dtype.itemsize
        + math.prod(specs.scratch_ptrs_shape) * specs.scratch_ptrs_dtype.itemsize
    )


def register_source(store: HostStore, src: WeightSource, owned_entry_ids: list[int]) -> int:
    """Register `FileTensor` (deduplicated) or CPU `Tensor` (tracked in `owned_entry_ids`)."""
    if isinstance(src, FileTensor):
        return store._register_cached_file(src)
    entry_id = store._register(src)
    owned_entry_ids.append(entry_id)
    return entry_id


def unregister_entries(store: HostStore, entry_ids: Iterable[int]) -> None:
    """Best-effort unregister every unguarded `entry_id`, re-raising the first exception."""
    first_err: BaseException | None = None
    for entry_id in entry_ids:
        try:
            store._unregister(entry_id)
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def transfer_tensors(
    store: HostStore,
    entry_ids: Sequence[int],
    bufs: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    ptrs: Sequence[int] | None = None,
    stage_fn: StageBatchFn | None = None,
    on_ticket: OnTicketFn | None = None,
) -> int:
    """Transfer `entry_ids` into `bufs` via MailboxStager, CPU host read, or batched GPU DMA."""
    if not entry_ids:
        return 0
    if stage_fn is not None:
        stage_fn(entry_ids, bufs, stream)
        return 0
    if device.type == "cpu" and store.runtime.backend != "fake":
        for entry_id, buf in zip(entry_ids, bufs, strict=True):
            actual = store._raw.entry_bytes(entry_id)
            if actual != int(buf.nbytes):
                raise ValueError(
                    f"Registered entry size ({actual}B) does not match destination buffer "
                    f"size ({int(buf.nbytes)}B)."
                )
            if actual > 0:
                buf.zero_()
                store._read_cpu_region((entry_id,), buf, (0,))
        return 0
    resolved_ptrs = ptrs if ptrs is not None else [int(b.data_ptr()) for b in bufs]
    ticket = store._transfer_batch_to_gpu(
        entry_ids,
        resolved_ptrs,
        stream=stream,
        device=device,
    )
    if on_ticket is not None and ticket != 0:
        on_ticket(ticket, bufs)
    return ticket


def transfer_tensors_sync(
    store: HostStore,
    entry_ids: Sequence[int],
    bufs: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    guard: EntryGuard | None = None,
) -> None:
    """Step-boundary synchronous H2D transfer (completes DMA ticket and syncs CUDA stream)."""
    ticket = transfer_tensors(
        store,
        entry_ids,
        bufs,
        device=device,
        stream=stream,
        on_ticket=(
            None if guard is None else lambda tk, b: guard.record_ticket(stream, tk, b)
        ),
    )
    if ticket != 0:
        store._sync_ticket(ticket, device=device)
        if guard is not None:
            guard.clear_ticket(stream, ticket)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.current_stream(device).synchronize()


class StreamPair:
    """Lazily initialized dedicated copy CUDA stream + fork event for one offloader."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._cuda: tuple[torch.cuda.Stream, torch.cuda.Event] | None = None

    @property
    def copy(self) -> torch.cuda.Stream | None:
        return None if self._cuda is None else self._cuda[0]

    def ensure_cuda(self) -> None:
        if self.device.type == "cuda" and self._cuda is None:
            with torch.cuda.device(self.device):
                self._cuda = (
                    torch.cuda.Stream(device=self.device),
                    torch.cuda.Event(enable_timing=False),
                )

    def compute_handle(self) -> int:
        return current_stream_handle(self.device) if self.device.type == "cuda" else 1

    def copy_handle(self) -> int:
        return int(self._cuda[0].cuda_stream) if self._cuda is not None else 2

    def fork_copy_from_compute(self) -> torch.cuda.Stream | None:
        """Order `self.copy` after the current compute stream via the fork event."""
        if self._cuda is None:
            return None
        copy_s, fork_ev = self._cuda
        comp = torch.cuda.current_stream(self.device)
        fork_ev.record(comp)
        copy_s.wait_event(fork_ev)
        return comp

    def sync_all(self) -> None:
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
        max_items: int = 64,
        max_slabs: int = 1,
        max_slab_bytes: Sequence[int],
        max_bounce_items: int | None = None,
        enable_evict: bool = False,
        guard: EntryGuard | None = None,
    ) -> None:
        self.store = store
        self.device = device
        self._guard = guard
        self.max_items = mailbox_max_items(max_items)
        self.max_slabs = int(max_slabs)
        self.specs = host_mailbox_specs(
            num_slots=num_slots,
            max_items=self.max_items,
            max_slabs=self.max_slabs,
        )
        resolved_bounce = (
            self.max_items
            if max_bounce_items is None
            else max(1, min(self.max_items, int(max_bounce_items)))
        )

        self._stager: _core.MailboxStager | None = None
        self._mailbox: HostMailbox | None = None
        self._vram_bytes = 0

        if device.type == "cuda":
            with torch.inference_mode(False), device_ctx(device):
                ring_ptr = torch.zeros((1,), dtype=torch.int64, device=device)
                is_live = type(ring_ptr) is torch.Tensor
                if is_live:
                    dev_id = 0 if device.index is None else int(device.index)
                    stager = _core.MailboxStager(
                        store._raw,
                        num_slots,
                        self.max_items,
                        self.max_slabs,
                        list(max_slab_bytes),
                        resolved_bounce,
                        enable_evict,
                        dev_id,
                    )
                    try:
                        ptr_u64 = stager.ring_device_ptr
                        ptr_i64 = ptr_u64 - (1 << 64) if ptr_u64 >= (1 << 63) else ptr_u64
                        ring_ptr.fill_(ptr_i64)
                        mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=self.specs)
                        keep: list[object] = [ring_ptr, mailbox.state, mailbox.scratch_ptrs]
                        if guard is not None:
                            keep.append(guard)
                        stager.retain(keep)
                        torch.cuda.current_stream(device).synchronize()
                    except BaseException:
                        stager.close()
                        raise
                    self._stager = stager
                    self._mailbox = mailbox
                    self._vram_bytes = allocated_device_bytes(
                        (ring_ptr, mailbox.state, mailbox.scratch_ptrs)
                    )
                else:
                    # FakeTensorMode / torch.compile tracing: GPU handle without live worker thread.
                    self._mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=self.specs)
                    self._vram_bytes = mailbox_vram_bytes(self.max_items, self.max_slabs)
        elif device.type == "meta":
            with torch.inference_mode(False):
                ring_ptr = torch.zeros((1,), dtype=torch.int64, device="meta")
                self._mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=self.specs)
        elif device.type == "cpu" and store.runtime.backend == "fake":
            stager = _core.MailboxStager(
                store._raw,
                num_slots,
                self.max_items,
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

    def check_error(self) -> None:
        if self._stager is not None:
            self._stager.check_error()

    def drain(self) -> None:
        """Synchronize GPU + worker post-`done_seq` cleanup and verify no host/GPU mailbox fault."""
        if self._stager is not None:
            self._stager.drain()
        mb = self._mailbox
        if mb is not None and type(mb.status) is torch.Tensor and mb.status.device.type == "cuda":
            status = int(mb.status.item())
            if status != 0:
                raise RuntimeError(f"HostMailbox is poisoned on GPU (status={status}).")

    def fetch_slabs(
        self,
        slabs: Sequence[torch.Tensor],
        ids_i32: torch.Tensor,
        num_items: int,
        tag: int,
        *,
        keep_alive: Sequence[object] = (),
    ) -> None:
        """Fetch `num_items` rows into `slabs` via live `HostMailbox` or `FakeGpuRuntime` CPU."""
        if self._mailbox is not None:
            num_ops = torch.full((1,), num_items, dtype=torch.int32, device=self.device)
            cache_exchange_slabs_(
                slabs,
                self._mailbox,
                num_ops=num_ops,
                fetch_items=ids_i32,
                tag=tag,
            )
            if self._stager is not None and keep_alive:
                self._stager.retain((*keep_alive, ids_i32, num_ops))
            return
        stager = self._stager
        if stager is None:
            return
        ids_list = [int(x) for x in ids_i32.tolist()]
        slab_bytes = [int(s.shape[1]) for s in slabs]
        slab_bases = [int(s.data_ptr()) for s in slabs]
        for off in range(0, num_items, self.max_items):
            cnt = min(self.max_items, num_items - off)
            dst_ptrs = [
                [base + (off + k) * width for k in range(cnt)]
                for base, width in zip(slab_bases, slab_bytes, strict=True)
            ]
            stager.simulate_gpu_exchange(
                tag,
                ids_list[off : off + cnt],
                [],
                (0, 0, 0, 0),
                slab_bytes,
                dst_ptrs,
                [],
            )

    def fetch_segmented_tensor(
        self,
        entry_id: int,
        buf: torch.Tensor,
        segment_bytes: int,
        *,
        keep_alive: Sequence[object] = (),
    ) -> None:
        """Stage a full tensor `buf` from `entry_id` in `segment_bytes` segments (live CUDA or fake CPU)."""
        total_bytes = int(buf.nbytes)
        if total_bytes == 0:
            return
        u8 = buf.reshape(-1).view(torch.uint8)
        full_segments, rem = divmod(total_bytes, segment_bytes)
        stager = self._stager
        if full_segments > 0:
            slab = u8[: full_segments * segment_bytes].reshape(full_segments, segment_bytes)
            fetch_ids = torch.arange(full_segments, dtype=torch.int32, device=self.device)
            segments = [(entry_id, c * segment_bytes, segment_bytes) for c in range(full_segments)]
            tag = (
                stager.register_segmented_batch(segment_bytes, segments, (buf, slab, *keep_alive))
                if stager is not None
                else 0
            )
            self.fetch_slabs((slab,), fetch_ids, full_segments, tag, keep_alive=(buf, slab, *keep_alive))
        if rem > 0:
            src_off = full_segments * segment_bytes
            fetch_id = torch.zeros((1,), dtype=torch.int32, device=self.device)
            padded = rem if rem % 4 == 0 else align_up(rem, 16)
            tail_slab = (
                u8[src_off:].reshape(1, rem)
                if padded == rem
                else torch.empty((1, padded), dtype=torch.uint8, device=self.device)
            )
            tag = (
                stager.register_segmented_batch(
                    padded, [(entry_id, src_off, rem)], (buf, tail_slab, *keep_alive)
                )
                if stager is not None
                else 0
            )
            self.fetch_slabs(
                (tail_slab,), fetch_id, 1, tag, keep_alive=(buf, tail_slab, *keep_alive)
            )
            if padded != rem:
                u8[src_off:].copy_(tail_slab[0, :rem])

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
