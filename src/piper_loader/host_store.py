"""Unified 3-tier HostStore, GpuRuntime, and internal transfer/mailbox helpers."""

from __future__ import annotations

import contextlib
import ctypes
import math
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from piper_kernels.cache import HostMailbox, cache_exchange_slabs_, host_mailbox_specs

from . import _core
from ._core import MappedHostBuffer
from ._packing import align_up, allocated_device_bytes
from .checkpoint import FileSlice, WeightSource

_StageBatchFn = Callable[[Sequence[int], Sequence[torch.Tensor], int], None]
_OnTicketFn = Callable[[int, Sequence[torch.Tensor]], None]
_EntryGuard = _core.EntryGuard


def default_ram_budgets() -> tuple[int, int]:
    """Return OS/cgroup/WDDM-derived `(max_pinned_bytes, max_pageable_bytes)`."""
    return _core.py_default_ram_budgets()


def _validate_frozen_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise ValueError(f"Host tensor must live on CPU; got {tensor.device}.")
    if tensor.requires_grad:
        raise ValueError("Host tensor must be frozen (requires_grad=False).")
    return tensor.detach().contiguous()


def _validate_dst_tensor(dst: torch.Tensor, expected_dev: str, op: str) -> None:
    if dst.device.type != expected_dev:
        raise ValueError(f"{op} destination must live on {expected_dev}; got {dst.device}.")
    if dst.requires_grad:
        raise ValueError(f"{op} destination must not require gradients.")
    if not dst.is_contiguous():
        raise ValueError(f"{op} destination must be contiguous.")


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Extract contiguous raw bytes from a frozen CPU tensor (zero-overhead C memcpy)."""
    contig = _validate_frozen_cpu_tensor(tensor)
    if contig.nbytes == 0:
        return b""
    return ctypes.string_at(int(contig.data_ptr()), int(contig.nbytes))


def resolve_device(device: torch.device | str) -> torch.device:
    """Resolve `device`, pinning unindexed `"cuda"` to the concrete current CUDA/HIP index."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


def _device_ctx(
    device: torch.device, *, enabled: bool = True
) -> contextlib.AbstractContextManager[object]:
    """Activate `device` when it is a live CUDA/HIP device and `enabled` is true."""
    return torch.cuda.device(device) if enabled and device.type == "cuda" else contextlib.nullcontext()


def _resolve_cuda_device_index(device: torch.device | str | int | None) -> int | None:
    """Resolve an optional device specification into a concrete CUDA/HIP device index."""
    if device is None:
        return None
    if isinstance(device, bool):
        raise TypeError("device must be a torch.device, str, int, or None; got bool.")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device index must be >= 0; got {device}.")
        return device
    dev = resolve_device(device)
    if dev.type == "cuda":
        assert dev.index is not None
        return int(dev.index)
    if dev.type == "cpu":
        return None
    raise ValueError(f"Unsupported device type for HostStore: {dev}.")


def _current_stream_handle(device: torch.device) -> int:
    """Return opaque CUDA/HIP stream pointer (`0` for CPU/fake devices)."""
    if device.type == "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    return 0


def _mailbox_max_items(requested: int) -> int:
    """Round `requested` up to a valid `HostMailbox` power-of-two `max_items` in `[16, 256]`."""
    clamped = max(16, min(256, int(requested)))
    return 1 << (clamped - 1).bit_length()


def _mailbox_vram_bytes(max_items: int, max_slabs: int) -> int:
    """Return exact GPU control-tensor VRAM bytes for one `HostMailbox`."""
    specs = host_mailbox_specs(num_slots=2, max_items=max_items, max_slabs=max_slabs)
    return (
        8
        + math.prod(specs.state_shape) * specs.state_dtype.itemsize
        + math.prod(specs.scratch_ptrs_shape) * specs.scratch_ptrs_dtype.itemsize
    )


class GpuRuntime:
    """Runtime-loaded CUDA/ROCm backend or deterministic CPU `fake()` test runtime."""

    _raw: _core.GpuRuntime

    def __init__(self) -> None:
        raise TypeError("Construct GpuRuntime via GpuRuntime.auto(), .cuda(), .hip(), or .fake()")

    @classmethod
    def _from_raw(cls, raw: _core.GpuRuntime) -> GpuRuntime:
        inst = object.__new__(cls)
        inst._raw = raw
        return inst

    @classmethod
    def auto(cls) -> GpuRuntime:
        if getattr(torch.version, "hip", None) is not None:
            return cls._from_raw(_core.GpuRuntime.hip())
        if getattr(torch.version, "cuda", None) is not None:
            return cls._from_raw(_core.GpuRuntime.cuda())
        return cls._from_raw(_core.GpuRuntime.auto())

    @classmethod
    def cuda(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.cuda())

    @classmethod
    def hip(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.hip())

    @classmethod
    def fake(cls) -> GpuRuntime:
        return cls._from_raw(_core.GpuRuntime.fake())

    @property
    def backend(self) -> str:
        return self._raw.backend

    def is_stream_capturing(self, stream: int) -> bool:
        return self._raw.is_stream_capturing(stream)

    def stream_query(self, stream: int) -> bool:
        return self._raw.stream_query(stream)

    def device_synchronize(self, device_id: int) -> None:
        self._raw.device_synchronize(device_id)

    def device_can_access_peer(self, device_id: int, peer_device_id: int) -> bool:
        return self._raw.device_can_access_peer(device_id, peer_device_id)

    def device_enable_peer_access(self, device_id: int, peer_device_id: int) -> None:
        self._raw.device_enable_peer_access(device_id, peer_device_id)

    def alloc_mapped_host(self, size: int) -> MappedHostBuffer:
        return self._raw.alloc_mapped_host(size)

    def fake_stats(self) -> dict[str, int]:
        return self._raw.fake_stats()


@dataclass(frozen=True)
class HostStoreStats:
    pinned_used_bytes: int
    pinned_reserved_bytes: int
    pageable_used_bytes: int
    pageable_reserved_bytes: int
    state_used_bytes: int
    io_buffer_reserved_bytes: int
    max_pinned_bytes: int
    max_pageable_bytes: int
    num_pinned_entries: int
    num_pageable_entries: int
    num_state_entries: int
    pinned_hits: int
    pageable_hits: int
    disk_reads: int
    promotions: int
    demotions: int


class HostStore:
    """Unified pinned RAM + pageable RAM + NVMe host store for weights and runtime state.

    One `HostStore` instance can be shared across multiple models, `StateCache`s,
    and 1-4 local GPUs on a single node.
    """

    def __init__(
        self,
        runtime: GpuRuntime | None = None,
        *,
        max_pinned_bytes: int | None = None,
        max_pageable_bytes: int | None = None,
        chunk_bytes: int = 256 * 1024 * 1024,
        num_io_buffers: int = 4,
        io_buffer_bytes: int = 4 * 1024 * 1024,
        direct_io: bool = True,
    ) -> None:
        resolved_rt = GpuRuntime.auto() if runtime is None else runtime
        self.runtime = resolved_rt
        self._direct_io = bool(direct_io)
        self._raw = _core.HostStore(
            resolved_rt._raw,
            max_pinned_bytes,
            max_pageable_bytes,
            chunk_bytes,
            num_io_buffers,
            io_buffer_bytes,
            direct_io,
        )
        self._file_cache_lock = threading.RLock()
        self._file_cache: dict[_core.SliceIdentity, int] = {}
        self._wid_to_file_key: dict[int, _core.SliceIdentity] = {}

    def _register(self, source: WeightSource) -> int:
        if isinstance(source, FileSlice):
            return self._raw.register_file_slice(source._raw)
        contig = _validate_frozen_cpu_tensor(source)
        return self._raw.register_cpu_ptr(int(contig.data_ptr()), int(contig.nbytes))

    def _register_cached_file(self, source: FileSlice) -> int:
        """Deduplicate a `FileSlice` by OS identity (non-refcounted store-lifetime entry)."""
        key = source._identity_key()
        with self._file_cache_lock:
            wid = self._file_cache.get(key)
            if wid is None:
                wid = self._register(source)
                self._file_cache[key] = wid
                self._wid_to_file_key[wid] = key
            return wid

    def _register_packed_record(
        self,
        record_stride: int,
        fields: Sequence[tuple[int, WeightSource]],
    ) -> int:
        file_fields: list[tuple[int, _core.TensorSlice]] = []
        mem_fields: list[tuple[int, bytes]] = []
        for offset, src in fields:
            if isinstance(src, FileSlice):
                file_fields.append((offset, src._raw))
            else:
                mem_fields.append((offset, _tensor_to_bytes(src)))
        return self._raw.register_packed_record(record_stride, file_fields, mem_fields)

    def _unregister(self, entry_id: int) -> None:
        """Unregister `entry_id`; production callers only unregister private non-cached IDs."""
        with self._file_cache_lock:
            key = self._wid_to_file_key.pop(entry_id, None)
            if key is not None and self._file_cache.get(key) == entry_id:
                self._file_cache.pop(key, None)
        self._raw.unregister_entry(entry_id)

    def _read_cpu_tensor(
        self,
        entry_id: int,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        expected = math.prod(shape) * dtype.itemsize
        actual = self._raw.entry_nbytes(entry_id)
        if actual != expected:
            raise ValueError(
                f"Registered entry size ({actual}B) does not match shape {shape} "
                f"and dtype {dtype} ({expected}B)."
            )
        with torch.inference_mode(False):
            # Zero-init so Rust `&mut [u8]` never observes uninitialized host memory.
            out = torch.zeros(shape, dtype=dtype, device="cpu")
        if expected > 0:
            self._read_cpu_region((entry_id,), out, (0,))
        return out

    def _read_cpu_region(
        self,
        entry_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
    ) -> None:
        _validate_dst_tensor(dst, "cpu", "read_cpu_region")
        self._raw.read_cpu_region(
            entry_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
        )

    def _resolve_gpu_device_id(
        self,
        device: torch.device | str | int | None,
        op: str,
    ) -> int | None:
        if device is None:
            if self.runtime.backend == "fake":
                return None
            return _resolve_cuda_device_index("cuda")
        device_id = _resolve_cuda_device_index(device)
        if self.runtime.backend == "fake":
            if not isinstance(device, int) and device_id is not None:
                raise ValueError(f"{op} cannot target CUDA/HIP device {device!r} on fake runtime.")
            return device_id
        if device_id is None:
            raise ValueError(
                f"{op} requires a CUDA/HIP device on {self.runtime.backend} "
                f"runtime; got {device!r}."
            )
        return device_id

    def _transfer_batch_to_gpu(
        self,
        entry_ids: Sequence[int],
        dst_gpu_ptrs: Sequence[int],
        *,
        stream: int,
        device: torch.device | str | int | None = None,
    ) -> int:
        device_id = self._resolve_gpu_device_id(device, "transfer_batch_to_gpu")
        return self._raw.transfer_batch_to_gpu(
            entry_ids,
            dst_gpu_ptrs,
            stream,
            device_id,
        )

    def _transfer_region_to_gpu(
        self,
        entry_ids: Sequence[int],
        dst: torch.Tensor,
        dst_offsets: Sequence[int],
        *,
        stream: int,
    ) -> int:
        expected_dev = "cpu" if self.runtime.backend == "fake" else "cuda"
        _validate_dst_tensor(dst, expected_dev, "transfer_region_to_gpu")
        device_id = _resolve_cuda_device_index(dst.device)
        return self._raw.transfer_region_to_gpu(
            entry_ids,
            dst_offsets,
            int(dst.data_ptr()),
            int(dst.nbytes),
            stream,
            device_id,
        )

    def _cool_entries(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.cool_entries(entry_ids)

    def _reserve_pinned_for(self, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            self._raw.reserve_pinned_for(entry_ids)

    def _reserve_pinned_for_state(self, entry_bytes: int, count: int) -> None:
        if entry_bytes > 0 and count > 0:
            self._raw.reserve_pinned_for_state(entry_bytes, count)

    def _sync_ticket(
        self,
        ticket: int,
        *,
        device: torch.device | str | int | None = None,
    ) -> None:
        if isinstance(ticket, bool) or not isinstance(ticket, int):
            raise TypeError(f"ticket must be an int; got {type(ticket).__name__}.")
        if ticket < 0:
            raise ValueError(f"ticket must be >= 0; got {ticket}.")
        device_id = self._resolve_gpu_device_id(device, "sync_ticket")
        self._raw.sync_ticket(ticket, device_id)

    def _new_guard(self, device: torch.device) -> _core.EntryGuard:
        dev_id = device.index if device.type == "cuda" else None
        return _core.EntryGuard(self._raw, dev_id)

    def set_budgets(
        self,
        max_pinned_bytes: int,
        max_pageable_bytes: int,
    ) -> None:
        self._raw.set_budgets(max_pinned_bytes, max_pageable_bytes)

    def clear_idle(self) -> None:
        self._raw.clear_idle()

    @property
    def stats(self) -> HostStoreStats:
        return HostStoreStats(**self._raw.stats())


# --- Shared internal transfer & mailbox helpers -----------------------------


def _register_source(store: HostStore, src: WeightSource, owned_wids: list[int]) -> int:
    """Register `FileSlice` (deduplicated) or CPU `Tensor` (tracked in `owned_wids`)."""
    if isinstance(src, FileSlice):
        return store._register_cached_file(src)
    wid = store._register(src)
    owned_wids.append(wid)
    return wid


def _unregister_wids(
    store: HostStore,
    wids: Iterable[int],
    *,
    guard: _core.EntryGuard | None = None,
) -> None:
    """Best-effort unregister every `entry_id`, re-raising the first exception."""
    first_err: BaseException | None = None
    for wid in wids:
        try:
            store._unregister(wid)
            if guard is not None:
                guard.untrack_wids((wid,))
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def _transfer_tensors(
    store: HostStore,
    wids: Sequence[int],
    bufs: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    ptrs: Sequence[int] | None = None,
    stage_fn: _StageBatchFn | None = None,
    on_ticket: _OnTicketFn | None = None,
) -> int:
    """Transfer `wids` into `bufs` via MailboxStager, CPU host read, or batched GPU DMA."""
    if not wids:
        return 0
    if stage_fn is not None:
        stage_fn(wids, bufs, stream)
        return 0
    if device.type == "cpu" and store.runtime.backend != "fake":
        for wid, buf in zip(wids, bufs, strict=True):
            actual = store._raw.entry_nbytes(wid)
            if actual != int(buf.nbytes):
                raise ValueError(
                    f"Registered entry size ({actual}B) does not match destination buffer "
                    f"size ({int(buf.nbytes)}B)."
                )
            if actual > 0:
                buf.zero_()
                store._read_cpu_region((wid,), buf, (0,))
        return 0
    resolved_ptrs = ptrs if ptrs is not None else [int(b.data_ptr()) for b in bufs]
    ticket = store._transfer_batch_to_gpu(
        wids,
        resolved_ptrs,
        stream=stream,
        device=device,
    )
    if on_ticket is not None and ticket != 0:
        on_ticket(ticket, bufs)
    return ticket


class _OwnedWids:
    """Tracks private CPU entry IDs owned by one sub-loader alongside its RAII `_EntryGuard`."""

    def __init__(self, store: HostStore, guard: _EntryGuard) -> None:
        self._store = store
        self._guard = guard
        self._wids: list[int] = []

    def track(self, wids: Iterable[int]) -> None:
        tracked = list(wids)
        if tracked:
            self._wids.extend(tracked)
            self._guard.track_wids(tracked)

    def unregister_all(self) -> None:
        wids = list(self._wids)
        self._wids.clear()
        _unregister_wids(self._store, wids, guard=self._guard)


def _transfer_tensors_sync(
    store: HostStore,
    wids: Sequence[int],
    bufs: Sequence[torch.Tensor],
    *,
    device: torch.device,
    stream: int,
    guard: _EntryGuard | None = None,
) -> None:
    """Step-boundary synchronous H2D transfer (completes DMA ticket and syncs CUDA stream)."""
    ticket = _transfer_tensors(
        store,
        wids,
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


class _StreamPair:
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
        return _current_stream_handle(self.device) if self.device.type == "cuda" else 1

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


class _MailboxHandle:
    """Pairs one single-stream `HostMailbox` GPU handle with its Rust `MailboxStager` worker."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        num_slots: int = 2,
        max_items: int = 64,
        max_slabs: int = 1,
        slab_max_bytes: Sequence[int],
        max_bounce_items: int | None = None,
        enable_evict: bool = False,
    ) -> None:
        self.store = store
        self.device = device
        self.max_items = _mailbox_max_items(max_items)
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
            with torch.inference_mode(False), _device_ctx(device):
                ring_ptr = torch.zeros((1,), dtype=torch.int64, device=device)
                is_live = type(ring_ptr) is torch.Tensor
                if is_live:
                    dev_id = 0 if device.index is None else int(device.index)
                    stager = _core.MailboxStager(
                        store._raw,
                        num_slots,
                        self.max_items,
                        self.max_slabs,
                        list(slab_max_bytes),
                        resolved_bounce,
                        enable_evict,
                        dev_id,
                    )
                    try:
                        ptr_u64 = stager.ring_device_ptr
                        ptr_i64 = ptr_u64 - (1 << 64) if ptr_u64 >= (1 << 63) else ptr_u64
                        ring_ptr.fill_(ptr_i64)
                        mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=self.specs)
                        stager.retain((ring_ptr, mailbox.state, mailbox.scratch_ptrs))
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
                    self._vram_bytes = _mailbox_vram_bytes(self.max_items, self.max_slabs)
        elif device.type == "meta":
            with torch.inference_mode(False):
                ring_ptr = torch.zeros((1,), dtype=torch.int64, device="meta")
                self._mailbox = HostMailbox(device=device, ring_ptr=ring_ptr, specs=self.specs)
        elif device.type == "cpu" and store.runtime.backend == "fake":
            self._stager = _core.MailboxStager(
                store._raw,
                num_slots,
                self.max_items,
                self.max_slabs,
                list(slab_max_bytes),
                resolved_bounce,
                enable_evict,
                0,
            )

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
        slab_widths = [int(s.shape[1]) for s in slabs]
        slab_bases = [int(s.data_ptr()) for s in slabs]
        for off in range(0, num_items, self.max_items):
            cnt = min(self.max_items, num_items - off)
            dst_ptrs = [
                [base + (off + k) * width for k in range(cnt)]
                for base, width in zip(slab_bases, slab_widths, strict=True)
            ]
            stager.simulate_gpu_exchange(
                tag,
                ids_list[off : off + cnt],
                [],
                (0, 0, 0, 0),
                slab_widths,
                dst_ptrs,
                [],
            )

    def fetch_chunked_tensor(
        self,
        wid: int,
        buf: torch.Tensor,
        chunk_bytes: int,
        *,
        keep_alive: Sequence[object] = (),
    ) -> None:
        """Stage a full tensor `buf` from `wid` in `chunk_bytes` chunks (live CUDA or fake CPU)."""
        nbytes = int(buf.nbytes)
        if nbytes == 0:
            return
        u8 = buf.reshape(-1).view(torch.uint8)
        full_chunks, rem = divmod(nbytes, chunk_bytes)
        stager = self._stager
        if full_chunks > 0:
            slab = u8[: full_chunks * chunk_bytes].reshape(full_chunks, chunk_bytes)
            fetch_ids = torch.arange(full_chunks, dtype=torch.int32, device=self.device)
            chunks = [[(wid, c * chunk_bytes, 0, chunk_bytes)] for c in range(full_chunks)]
            tag = (
                stager.register_chunked_batch(chunk_bytes, chunks, (buf, slab, *keep_alive))
                if stager is not None
                else 0
            )
            self.fetch_slabs((slab,), fetch_ids, full_chunks, tag, keep_alive=(buf, slab, *keep_alive))
        if rem > 0:
            src_off = full_chunks * chunk_bytes
            fetch_id = torch.zeros((1,), dtype=torch.int32, device=self.device)
            padded = rem if rem % 4 == 0 else align_up(rem, 16)
            tail_slab = (
                u8[src_off:].reshape(1, rem)
                if padded == rem
                else torch.empty((1, padded), dtype=torch.uint8, device=self.device)
            )
            tag = (
                stager.register_chunked_batch(
                    padded, [[(wid, src_off, 0, rem)]], (buf, tail_slab, *keep_alive)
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
        finally:
            self._stager = None
            self._mailbox = None
            self._vram_bytes = 0
