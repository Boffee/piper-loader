"""Single-process multi-GPU collective mailbox allocator and lifecycle manager.

Bridges `piper_loader`'s dynamic `cudart`/`amdhip64` FFI (P2P enablement, RAII
mapped coherent pinned host buffers, and WDDM stream flushes) with
`piper_kernels.collectives.CollectiveMailbox` for 2-4 local GPUs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from typing import Literal

import torch
from piper_kernels.collectives import (
    CollectiveCapabilities,
    CollectiveMailbox,
    CollectiveMailboxSpecs,
    CollectiveOp,
    CollectiveTransport,
    collective_capabilities,
    collective_mailbox_specs,
)
from piper_kernels.collectives import all_gather as _kernel_all_gather
from piper_kernels.collectives import all_reduce as _kernel_all_reduce
from piper_kernels.collectives import barrier as _kernel_barrier
from piper_kernels.collectives import reduce_scatter as _kernel_reduce_scatter
from torch._subclasses.fake_tensor import FakeTensor

from . import _core
from .host_store import GpuRuntime, current_stream_handle

CollectiveTransportSelection = Literal["auto", "p2p_push", "host_mapped"]
NormGateType = Literal["silu", "sigmoid"]

_I64_SIGN_BIT = 1 << 63
_U64_MODULUS = 1 << 64

# Allocations whose owning CollectiveGroup was garbage-collected after device synchronization
# failed. Keeping them alive avoids GPU use-after-free when quiescence could not be proven.
_RETAINED_UNSAFE_BUFFERS: list[object] = []


def _u64_to_i64(ptr: int) -> int:
    """Pack an unsigned 64-bit pointer into signed int64 without losing bit 63."""
    return ptr - _U64_MODULUS if ptr >= _I64_SIGN_BIT else ptr


def _normalize_devices(
    devices: Sequence[torch.device | str | int],
) -> tuple[tuple[torch.device, ...], tuple[int, ...]]:
    if isinstance(devices, (str, bytes)) or not isinstance(devices, Sequence):
        raise TypeError("devices must be a sequence of CUDA/HIP devices or integer indices.")
    resolved: list[torch.device] = []
    device_ids: list[int] = []
    seen_indices: set[int] = set()
    for item in devices:
        if isinstance(item, bool):
            raise TypeError("device entry must be a torch.device, str, or int, got bool.")
        if isinstance(item, int):
            if item < 0:
                raise ValueError(f"device index must be non-negative, got {item}.")
            dev = torch.device("cuda", item)
        else:
            dev = torch.device(item)
        if dev.type != "cuda":
            raise ValueError(f"CollectiveGroup requires CUDA/HIP devices; got {dev}.")
        if dev.index is None:
            raise ValueError(
                f"CollectiveGroup requires explicit device indices (e.g. 'cuda:0'); got {dev}."
            )
        idx = int(dev.index)
        if idx in seen_indices:
            raise ValueError(f"Duplicate device index {idx} in CollectiveGroup devices.")
        seen_indices.add(idx)
        resolved.append(dev)
        device_ids.append(idx)
    if len(resolved) < 2:
        raise ValueError(f"CollectiveGroup requires at least 2 distinct GPUs; got {len(resolved)}.")
    return tuple(resolved), tuple(device_ids)


def _try_enable_full_mesh_p2p(
    runtime: GpuRuntime,
    device_ids: Sequence[int],
) -> tuple[bool, str | None]:
    """Probe and enable symmetric P2P peer access across every distinct ordered device pair."""
    for src in device_ids:
        for dst in device_ids:
            if src == dst:
                continue
            if not runtime.device_can_access_peer(src, dst):
                return False, f"GPU {src} cannot directly access peer GPU {dst}"
    for src in device_ids:
        for dst in device_ids:
            if src == dst:
                continue
            try:
                runtime.device_enable_peer_access(src, dst)
            except RuntimeError as exc:
                return False, f"enabling P2P from GPU {src} to GPU {dst} failed: {exc}"
    return True, None


def _probe_capabilities(
    devices: tuple[torch.device, ...],
    *,
    allow_unvalidated: bool,
) -> tuple[CollectiveCapabilities, ...]:
    caps = tuple(collective_capabilities(dev) for dev in devices)
    for dev, cap in zip(devices, caps, strict=True):
        if not cap.supported:
            raise ValueError(f"GPU collectives are unsupported on {dev}: {cap.reason}")
        if not cap.default_enabled and not allow_unvalidated:
            raise ValueError(
                f"GPU collectives on {dev} require allow_unvalidated=True: {cap.reason}"
            )
    return caps


def _resolve_transport(
    transport: CollectiveTransportSelection,
    caps: tuple[CollectiveCapabilities, ...],
    runtime: GpuRuntime,
    device_ids: tuple[int, ...],
) -> CollectiveTransport:
    all_support_p2p = all("p2p_push" in cap.supported_transports for cap in caps)
    all_support_host = all("host_mapped" in cap.supported_transports for cap in caps)

    if transport == "p2p_push":
        if not all_support_p2p:
            raise ValueError("p2p_push transport is not supported on all participating GPUs.")
        ok, reason = _try_enable_full_mesh_p2p(runtime, device_ids)
        if not ok:
            raise RuntimeError(f"Requested p2p_push transport is unavailable: {reason}")
        return "p2p_push"

    if transport == "host_mapped":
        if not all_support_host:
            raise ValueError("host_mapped transport is not supported on all participating GPUs.")
        return "host_mapped"

    if all_support_p2p:
        ok, _ = _try_enable_full_mesh_p2p(runtime, device_ids)
        if ok:
            return "p2p_push"
    if all_support_host:
        return "host_mapped"
    raise ValueError("No supported collective transport available across participating GPUs.")


def _tensor_data_ptr(tensor: torch.Tensor) -> int:
    if isinstance(tensor, FakeTensor) or tensor.device.type == "meta":
        return 0
    return int(tensor.data_ptr())


def _allocate_vram_buffers(
    devices: tuple[torch.device, ...],
    specs: CollectiveMailboxSpecs,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]], list[list[int]]]:
    data_bufs: list[torch.Tensor] = []
    flag_bufs: list[torch.Tensor] = []
    dptrs_all: list[int] = []
    fptrs_all: list[int] = []
    for dev in devices:
        data_buf = torch.empty(specs.data_bytes_per_rank, dtype=torch.uint8, device=dev)
        flag_buf = torch.zeros(specs.flag_shape_per_rank, dtype=specs.flag_dtype, device=dev)
        dptr = _tensor_data_ptr(data_buf)
        fptr = _tensor_data_ptr(flag_buf)
        if dptr % specs.alignment_bytes != 0:
            raise RuntimeError(f"VRAM data buffer on {dev} is not {specs.alignment_bytes}-byte aligned.")
        if fptr % specs.alignment_bytes != 0:
            raise RuntimeError(f"VRAM flag buffer on {dev} is not {specs.alignment_bytes}-byte aligned.")
        data_bufs.append(data_buf)
        flag_bufs.append(flag_buf)
        dptrs_all.append(_u64_to_i64(dptr))
        fptrs_all.append(_u64_to_i64(fptr))
    return data_bufs, flag_bufs, [dptrs_all for _ in devices], [fptrs_all for _ in devices]


def _allocate_mapped_host_buffers(
    runtime: GpuRuntime,
    devices: tuple[torch.device, ...],
    device_ids: tuple[int, ...],
    specs: CollectiveMailboxSpecs,
    host_data_bufs: list[_core.MappedHostBuffer],
    host_flag_bufs: list[_core.MappedHostBuffer],
) -> tuple[list[list[int]], list[list[int]]]:
    # Run cudaHostAlloc/hipHostMalloc under a participating GPU context rather than whatever
    # unrelated device (e.g. default GPU 0 or an iGPU) happens to be active on this thread.
    dev_ctx = (
        torch.cuda.device(devices[0])
        if runtime.backend != "fake" and torch.cuda.is_available()
        else nullcontext()
    )
    with dev_ctx:
        for _ in device_ids:
            host_data_bufs.append(runtime.alloc_mapped_host(specs.data_bytes_per_rank))
            host_flag_bufs.append(runtime.alloc_mapped_host(specs.flag_bytes_per_rank))
    dptrs_per_rank = [
        [_u64_to_i64(buf.device_pointer(dev_id)) for buf in host_data_bufs] for dev_id in device_ids
    ]
    fptrs_per_rank = [
        [_u64_to_i64(buf.device_pointer(dev_id)) for buf in host_flag_bufs] for dev_id in device_ids
    ]
    return dptrs_per_rank, fptrs_per_rank


class CollectiveGroup:
    """Owner of symmetric multi-GPU mailboxes for `piper_kernels.collectives`.

    Manages P2P probing/enablement, aligned VRAM inbox buffers (`"p2p_push"`) or
    RAII mapped coherent pinned host outboxes (`"host_mapped"`), per-rank
    :class:`~piper_kernels.collectives.CollectiveMailbox` handles, coordinated
    warmup, timeout poison inspection/reset, Windows WDDM command-queue flushes,
    and synchronized teardown.

    Callers may invoke the convenience methods on this group (`all_reduce`,
    `reduce_scatter`, `all_gather`, `barrier`) or pass `group[rank]` directly to
    `piper_kernels.collectives` and fused mailbox ops (`prepare_input`,
    `linear_projections`).

    Lifecycle contract: `reset()` and `close()` are step-boundary operations.
    Callers must stop launching new collective work from worker threads before
    invoking `reset()` or `close()`.
    """

    def __init__(
        self,
        devices: Sequence[torch.device | str | int],
        *,
        transport: CollectiveTransportSelection = "auto",
        slot_bytes: int = 256 * 1024,
        num_slots: int = 2,
        max_blocks: int = 16,
        timeout_ns: int | None = None,
        allow_unvalidated: bool = False,
        runtime: GpuRuntime | None = None,
        warmup: bool = False,
    ) -> None:
        self._closed = True
        self._vram_data_bufs: list[torch.Tensor] = []
        self._vram_flag_bufs: list[torch.Tensor] = []
        self._host_data_bufs: list[_core.MappedHostBuffer] = []
        self._host_flag_bufs: list[_core.MappedHostBuffer] = []
        self._states: list[torch.Tensor] = []
        self._mailboxes: tuple[CollectiveMailbox, ...] = ()

        if transport not in ("auto", "p2p_push", "host_mapped"):
            raise ValueError(
                f"transport must be 'auto', 'p2p_push', or 'host_mapped'; got {transport!r}."
            )
        if not isinstance(allow_unvalidated, bool):
            raise TypeError(f"allow_unvalidated must be bool, got {type(allow_unvalidated).__name__}.")

        self._devices, self._device_ids = _normalize_devices(devices)
        self._capabilities = _probe_capabilities(self._devices, allow_unvalidated=allow_unvalidated)
        self._requires_host_stream_flush = any(
            cap.requires_host_stream_flush for cap in self._capabilities
        )
        self._runtime = GpuRuntime.auto() if runtime is None else runtime

        resolved_transport = _resolve_transport(
            transport, self._capabilities, self._runtime, self._device_ids
        )
        self._specs: CollectiveMailboxSpecs = collective_mailbox_specs(
            len(self._devices),
            transport=resolved_transport,
            slot_bytes=slot_bytes,
            num_slots=num_slots,
            max_blocks=max_blocks,
        )

        try:
            with torch.inference_mode(False):
                if resolved_transport == "p2p_push":
                    (
                        self._vram_data_bufs,
                        self._vram_flag_bufs,
                        dptrs_per_rank,
                        fptrs_per_rank,
                    ) = _allocate_vram_buffers(self._devices, self._specs)
                else:
                    dptrs_per_rank, fptrs_per_rank = _allocate_mapped_host_buffers(
                        self._runtime,
                        self._devices,
                        self._device_ids,
                        self._specs,
                        self._host_data_bufs,
                        self._host_flag_bufs,
                    )

                mailboxes: list[CollectiveMailbox] = []
                for rank, dev in enumerate(self._devices):
                    state = torch.zeros(
                        self._specs.state_shape, dtype=self._specs.state_dtype, device=dev
                    )
                    data_ptrs = torch.tensor(dptrs_per_rank[rank], dtype=torch.int64, device=dev)
                    flag_ptrs = torch.tensor(fptrs_per_rank[rank], dtype=torch.int64, device=dev)
                    self._states.append(state)
                    mailboxes.append(
                        CollectiveMailbox(
                            rank=rank,
                            device=dev,
                            data_ptrs=data_ptrs,
                            flag_ptrs=flag_ptrs,
                            state=state,
                            specs=self._specs,
                            timeout_ns=timeout_ns,
                            allow_unvalidated=allow_unvalidated,
                        )
                    )
                self._mailboxes = tuple(mailboxes)
                self._closed = False

            # Ensure initial zeroing and pointer tables are globally visible to any non-default stream.
            self._synchronize_all_devices()
            if warmup:
                self.warmup()
        except BaseException:
            self._closed = True
            self._release_host_buffers()
            self._vram_data_bufs.clear()
            self._vram_flag_bufs.clear()
            self._states.clear()
            self._mailboxes = ()
            raise

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        try:
            self.close()
        except Exception:
            # GPU quiescence could not be established during GC; retain all backing buffers and
            # mailbox control tensors (state, data_ptrs, flag_ptrs) alive rather than letting
            # MappedHostBuffer::drop or PyTorch recycle active GPU memory.
            _RETAINED_UNSAFE_BUFFERS.extend(self._host_data_bufs)
            _RETAINED_UNSAFE_BUFFERS.extend(self._host_flag_bufs)
            _RETAINED_UNSAFE_BUFFERS.extend(self._vram_data_bufs)
            _RETAINED_UNSAFE_BUFFERS.extend(self._vram_flag_bufs)
            _RETAINED_UNSAFE_BUFFERS.extend(self._states)
            _RETAINED_UNSAFE_BUFFERS.extend(self._mailboxes)
            self._host_data_bufs.clear()
            self._host_flag_bufs.clear()
            self._vram_data_bufs.clear()
            self._vram_flag_bufs.clear()
            self._states.clear()
            self._mailboxes = ()
            self._closed = True

    @property
    def devices(self) -> tuple[torch.device, ...]:
        return self._devices

    @property
    def world_size(self) -> int:
        return len(self._devices)

    @property
    def transport(self) -> CollectiveTransport:
        return self._specs.transport

    @property
    def specs(self) -> CollectiveMailboxSpecs:
        return self._specs

    @property
    def capabilities(self) -> tuple[CollectiveCapabilities, ...]:
        return self._capabilities

    @property
    def requires_host_stream_flush(self) -> bool:
        return self._requires_host_stream_flush

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def mailboxes(self) -> tuple[CollectiveMailbox, ...]:
        self._require_open()
        return self._mailboxes

    def __len__(self) -> int:
        return len(self._devices)

    def __getitem__(self, rank: int) -> CollectiveMailbox:
        return self.mailbox(rank)

    def __iter__(self) -> Iterator[CollectiveMailbox]:
        return iter(self.mailboxes)

    def __enter__(self) -> CollectiveGroup:
        self._require_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("CollectiveGroup has been closed.")

    def _synchronize_all_devices(self) -> None:
        first_error: BaseException | None = None
        for dev_id in self._device_ids:
            try:
                self._runtime.device_synchronize(dev_id)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _release_host_buffers(self) -> None:
        bufs = (*self._host_data_bufs, *self._host_flag_bufs)
        self._host_data_bufs.clear()
        self._host_flag_bufs.clear()
        for buf in bufs:
            with suppress(Exception):
                buf.close()

    def mailbox(self, rank: int) -> CollectiveMailbox:
        """Return the validated :class:`CollectiveMailbox` for `rank`."""
        self._require_open()
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"rank must be an int, got {type(rank).__name__}.")
        if not (0 <= rank < len(self._mailboxes)):
            raise IndexError(f"rank {rank} out of range for world_size={len(self._mailboxes)}.")
        return self._mailboxes[rank]

    def warmup_only(self, rank: int) -> AbstractContextManager[None]:
        """Context manager compiling fused/mailbox Triton kernels on `rank` without launching."""
        return self.mailbox(rank).warmup_only()

    def warmup(
        self,
        ops: Sequence[CollectiveOp] | Literal["all"] = "all",
        *,
        dtypes: Sequence[torch.dtype] = (torch.bfloat16,),
        include_unaligned: bool = False,
    ) -> None:
        """Precompile plain collective Triton modules on all ranks and sync all devices."""
        self._require_open()
        for mb in self._mailboxes:
            mb.warmup(ops=ops, dtypes=dtypes, include_unaligned=include_unaligned)
        self._synchronize_all_devices()

    def flush_stream(self, rank: int, stream: int | None = None) -> None:
        """Submit queued GPU commands on Windows WDDM (no-op on Linux or during graph capture)."""
        dev = self.mailbox(rank).device
        if not self._requires_host_stream_flush:
            return
        # Switch active device so stream 0 (default stream) always queries `rank`'s GPU.
        dev_ctx = (
            torch.cuda.device(dev)
            if self._runtime.backend != "fake" and torch.cuda.is_available()
            else nullcontext()
        )
        with dev_ctx:
            handle = current_stream_handle(dev) if stream is None else int(stream)
            if not self._runtime.is_stream_capturing(handle):
                self._runtime.stream_query(handle)

    def all_reduce(
        self,
        rank: int,
        tensor: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float | None = None,
        norm_weight_offset: float | None = None,
        norm_gate: torch.Tensor | None = None,
        norm_gate_type: NormGateType = "silu",
        timeout_ns: int | None = None,
    ) -> torch.Tensor:
        """Run `piper_kernels.collectives.all_reduce` on `rank` and flush WDDM streams if needed."""
        result = _kernel_all_reduce(
            tensor,
            self.mailbox(rank),
            out=out,
            residual=residual,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            norm_weight_offset=norm_weight_offset,
            norm_gate=norm_gate,
            norm_gate_type=norm_gate_type,
            timeout_ns=timeout_ns,
        )
        self.flush_stream(rank)
        return result

    def reduce_scatter(
        self,
        rank: int,
        tensor: torch.Tensor,
        *,
        dim: int = 0,
        out: torch.Tensor | None = None,
        timeout_ns: int | None = None,
    ) -> torch.Tensor:
        """Run `piper_kernels.collectives.reduce_scatter` on `rank` and flush WDDM streams if needed."""
        result = _kernel_reduce_scatter(
            tensor,
            self.mailbox(rank),
            dim=dim,
            out=out,
            timeout_ns=timeout_ns,
        )
        self.flush_stream(rank)
        return result

    def all_gather(
        self,
        rank: int,
        tensor: torch.Tensor,
        *,
        dim: int = 0,
        out: torch.Tensor | None = None,
        timeout_ns: int | None = None,
    ) -> torch.Tensor:
        """Run `piper_kernels.collectives.all_gather` on `rank` and flush WDDM streams if needed."""
        result = _kernel_all_gather(
            tensor,
            self.mailbox(rank),
            dim=dim,
            out=out,
            timeout_ns=timeout_ns,
        )
        self.flush_stream(rank)
        return result

    def barrier(self, rank: int, *, timeout_ns: int | None = None) -> None:
        """Run `piper_kernels.collectives.barrier` on `rank` and flush WDDM streams if needed."""
        _kernel_barrier(self.mailbox(rank), timeout_ns=timeout_ns)
        self.flush_stream(rank)

    def poisoned_ranks(self) -> tuple[int, ...]:
        """Synchronize all ranks and return indices whose timeout poison latch is nonzero."""
        self._require_open()
        self._synchronize_all_devices()
        return tuple(
            rank for rank, mb in enumerate(self._mailboxes) if int(mb.status.item()) != 0
        )

    def reset(self) -> None:
        """Synchronize every rank and zero all state and flag buffers after a timeout/poison fault.

        Step-boundary operation: callers must stop submitting new collectives on worker threads
        before calling `reset()`.
        """
        self._require_open()
        self._synchronize_all_devices()
        with torch.inference_mode(False):
            for state in self._states:
                state.zero_()
            for flag_buf in self._vram_flag_bufs:
                flag_buf.zero_()
        for host_flag_buf in self._host_flag_bufs:
            host_flag_buf.zero()
        self._synchronize_all_devices()

    def close(self) -> None:
        """Synchronize every participating GPU and release all mailbox buffers (idempotent).

        Step-boundary operation: callers must stop submitting new collectives on worker threads
        before calling `close()`. If device synchronization fails (for example, when called
        during CUDA/HIP Graph capture), ownership of all backing buffers is retained and the
        group remains open so the caller can retry `close()` once GPU work has quiesced.
        """
        if self._closed:
            return
        self._synchronize_all_devices()
        self._closed = True
        self._release_host_buffers()
        self._vram_data_bufs.clear()
        self._vram_flag_bufs.clear()
        self._states.clear()
        self._mailboxes = ()
