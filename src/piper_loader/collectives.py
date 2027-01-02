"""Single-process multi-GPU collective mailbox allocator and lifecycle manager.

Bridges `piper_loader`'s dynamic `cudart`/`amdhip64` FFI (P2P enablement, RAII
mapped coherent pinned host buffers, and WDDM stream flushes) with
`piper_kernels.collectives.CollectiveMailbox` for 2-4 local GPUs.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Literal, Self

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

from . import _core
from ._packing import require_int, run_best_effort
from ._staging import (
    enter_device_context,
    get_current_stream_handle,
    is_current_stream_capturing,
    pack_u64_to_i64,
)
from .host_store import GpuRuntime

CollectiveTransportSelection = Literal["auto", "p2p_push", "host_mapped"]


@dataclass(frozen=True)
class _OpenGroup:
    mailboxes: tuple[CollectiveMailbox, ...]
    states: tuple[torch.Tensor, ...]
    vram_flags: tuple[torch.Tensor, ...]
    host_buffers: tuple[_core.MappedHostBuffer, ...]
    host_flags: tuple[_core.MappedHostBuffer, ...]
    guard: _core.DeviceSynchronizeGuard


def _close_host_buffers(buffers: Sequence[_core.MappedHostBuffer]) -> None:
    for buffer in buffers:
        with suppress(RuntimeError):
            buffer.close()


def _normalize_devices(
    devices: Sequence[torch.device | str | int],
) -> tuple[tuple[torch.device, ...], tuple[int, ...]]:
    if isinstance(devices, (str, bytes)) or not isinstance(devices, Sequence):
        raise TypeError("devices must be a sequence of CUDA/HIP devices or integer indices.")
    resolved: list[torch.device] = []
    device_ids: list[int] = []
    seen_indices: set[int] = set()
    for entry in devices:
        if isinstance(entry, bool):
            raise TypeError("device entry must be a torch.device, str, or int, got bool.")
        if isinstance(entry, int):
            if entry < 0:
                raise ValueError(f"device index must be non-negative, got {entry}.")
            device = torch.device("cuda", entry)
        else:
            device = torch.device(entry)
        if device.type != "cuda":
            raise ValueError(f"CollectiveGroup requires CUDA/HIP devices; got {device}.")
        if device.index is None:
            raise ValueError(
                f"CollectiveGroup requires explicit device indices (e.g. 'cuda:0'); got {device}."
            )
        index = int(device.index)
        if index in seen_indices:
            raise ValueError(f"Duplicate device index {index} in CollectiveGroup devices.")
        seen_indices.add(index)
        resolved.append(device)
        device_ids.append(index)
    if len(resolved) < 2:
        raise ValueError(
            f"CollectiveGroup requires at least 2 distinct GPUs; got {len(resolved)}."
        )
    return tuple(resolved), tuple(device_ids)


def _try_enable_full_mesh_p2p(
    runtime: GpuRuntime,
    device_ids: Sequence[int],
) -> tuple[bool, str | None]:
    """Probe and enable symmetric P2P peer access across every distinct ordered device pair."""
    for source_device in device_ids:
        for destination_device in device_ids:
            if source_device == destination_device:
                continue
            if not runtime.can_access_peer(source_device, destination_device):
                return (
                    False,
                    f"GPU {source_device} cannot directly access peer GPU {destination_device}",
                )
    for source_device in device_ids:
        for destination_device in device_ids:
            if source_device == destination_device:
                continue
            try:
                runtime.enable_peer_access(source_device, destination_device)
            except RuntimeError as error:
                return (
                    False,
                    f"enabling P2P from GPU {source_device} to GPU {destination_device} failed: {error}",
                )
    return True, None


def _probe_capabilities(
    devices: tuple[torch.device, ...],
    *,
    allow_unvalidated: bool,
) -> tuple[CollectiveCapabilities, ...]:
    capabilities = tuple(collective_capabilities(device) for device in devices)
    for device, capability in zip(devices, capabilities, strict=True):
        if not capability.supported:
            raise ValueError(f"GPU collectives are unsupported on {device}: {capability.reason}")
        if not capability.default_enabled and not allow_unvalidated:
            raise ValueError(
                f"GPU collectives on {device} require allow_unvalidated=True: {capability.reason}"
            )
    return capabilities


def _resolve_transport(
    transport: CollectiveTransportSelection,
    capabilities: tuple[CollectiveCapabilities, ...],
    runtime: GpuRuntime,
    device_ids: tuple[int, ...],
) -> CollectiveTransport:
    all_support_p2p = all("p2p_push" in capability.supported_transports for capability in capabilities)
    all_support_host = all(
        "host_mapped" in capability.supported_transports for capability in capabilities
    )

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


def _allocate_vram_buffers(
    runtime: GpuRuntime,
    devices: tuple[torch.device, ...],
    specs: CollectiveMailboxSpecs,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], list[list[int]], list[list[int]]]:
    data_buffers: list[torch.Tensor] = []
    flag_buffers: list[torch.Tensor] = []
    data_pointers: list[int] = []
    flag_pointers: list[int] = []
    is_fake = runtime.backend == "fake"
    for device in devices:
        data_buffer = torch.empty(specs.data_bytes_per_rank, dtype=torch.uint8, device=device)
        flag_buffer = torch.zeros(specs.flag_shape_per_rank, dtype=specs.flag_dtype, device=device)
        data_pointer = 0 if is_fake else int(data_buffer.data_ptr())
        flag_pointer = 0 if is_fake else int(flag_buffer.data_ptr())
        if data_pointer % specs.alignment_bytes != 0:
            raise RuntimeError(
                f"VRAM data buffer on {device} is not {specs.alignment_bytes}-byte aligned."
            )
        if flag_pointer % specs.alignment_bytes != 0:
            raise RuntimeError(
                f"VRAM flag buffer on {device} is not {specs.alignment_bytes}-byte aligned."
            )
        data_buffers.append(data_buffer)
        flag_buffers.append(flag_buffer)
        data_pointers.append(pack_u64_to_i64(data_pointer))
        flag_pointers.append(pack_u64_to_i64(flag_pointer))
    return (
        tuple(data_buffers),
        tuple(flag_buffers),
        [data_pointers for _ in devices],
        [flag_pointers for _ in devices],
    )


def _allocate_mapped_host_buffers(
    runtime: GpuRuntime,
    devices: tuple[torch.device, ...],
    device_ids: tuple[int, ...],
    specs: CollectiveMailboxSpecs,
) -> tuple[
    tuple[_core.MappedHostBuffer, ...],
    tuple[_core.MappedHostBuffer, ...],
    list[list[int]],
    list[list[int]],
]:
    host_data: list[_core.MappedHostBuffer] = []
    host_flags: list[_core.MappedHostBuffer] = []
    try:
        # Run cudaHostAlloc/hipHostMalloc under a participating GPU context rather than whatever
        # unrelated device (e.g. default GPU 0 or an iGPU) happens to be active on this thread.
        with enter_device_context(
            devices[0], enabled=runtime.backend != "fake" and torch.cuda.is_available()
        ):
            for _ in device_ids:
                host_data.append(runtime.allocate_mapped_host(specs.data_bytes_per_rank))
                host_flags.append(runtime.allocate_mapped_host(specs.flag_bytes_per_rank))
        data_pointers_per_rank = [
            [pack_u64_to_i64(buffer.get_device_pointer(device_id)) for buffer in host_data]
            for device_id in device_ids
        ]
        flag_pointers_per_rank = [
            [pack_u64_to_i64(buffer.get_device_pointer(device_id)) for buffer in host_flags]
            for device_id in device_ids
        ]
    except BaseException:
        _close_host_buffers((*host_data, *host_flags))
        raise
    return tuple(host_data), tuple(host_flags), data_pointers_per_rank, flag_pointers_per_rank


class CollectiveGroup:
    """Owner of symmetric multi-GPU mailboxes for `piper_kernels.collectives`.

    Manages P2P probing/enablement, aligned VRAM inbox buffers (`"p2p_push"`) or
    RAII mapped coherent pinned host outboxes (`"host_mapped"`), per-rank
    :class:`~piper_kernels.collectives.CollectiveMailbox` handles, coordinated
    warmup, timeout poison inspection/reset, Windows WDDM command-queue flushes,
    and synchronized teardown.

    Callers pass `group[rank]` directly to `piper_kernels.collectives.*` and fused
    mailbox operations (`prepare_input`, `linear_projections`), followed by
    `group.flush_stream(rank)` when submitting work on Windows WDDM.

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
        timeout_nanoseconds: int | None = None,
        allow_unvalidated: bool = False,
        runtime: GpuRuntime | None = None,
        warmup: bool = False,
    ) -> None:
        self._open: _OpenGroup | None = None

        if transport not in ("auto", "p2p_push", "host_mapped"):
            raise ValueError(
                f"transport must be 'auto', 'p2p_push', or 'host_mapped'; got {transport!r}."
            )
        if not isinstance(allow_unvalidated, bool):
            raise TypeError(
                f"allow_unvalidated must be bool, got {type(allow_unvalidated).__name__}."
            )
        if runtime is not None and not isinstance(runtime, GpuRuntime):
            raise TypeError(f"runtime must be a GpuRuntime or None; got {type(runtime).__name__}.")

        self._devices, self._device_ids = _normalize_devices(devices)
        self._capabilities = _probe_capabilities(self._devices, allow_unvalidated=allow_unvalidated)
        self._requires_host_stream_flush = any(
            capability.requires_host_stream_flush for capability in self._capabilities
        )
        self._runtime = GpuRuntime.create_auto() if runtime is None else runtime
        if any(is_current_stream_capturing(self._runtime, device) for device in self._devices):
            raise RuntimeError("Cannot construct CollectiveGroup during CUDA/HIP Graph capture.")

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

        host_buffers: tuple[_core.MappedHostBuffer, ...] = ()
        guard: _core.DeviceSynchronizeGuard | None = None
        try:
            with torch.inference_mode(False):
                if resolved_transport == "p2p_push":
                    vram_data, vram_flags, data_pointers_per_rank, flag_pointers_per_rank = (
                        _allocate_vram_buffers(self._runtime, self._devices, self._specs)
                    )
                    host_flags: tuple[_core.MappedHostBuffer, ...] = ()
                else:
                    vram_data, vram_flags = (), ()
                    host_data, host_flags, data_pointers_per_rank, flag_pointers_per_rank = (
                        _allocate_mapped_host_buffers(
                            self._runtime, self._devices, self._device_ids, self._specs
                        )
                    )
                    host_buffers = (*host_data, *host_flags)

                states_list: list[torch.Tensor] = []
                mailboxes_list: list[CollectiveMailbox] = []
                for rank, device in enumerate(self._devices):
                    state = torch.zeros(
                        self._specs.state_shape, dtype=self._specs.state_dtype, device=device
                    )
                    data_pointers = torch.tensor(
                        data_pointers_per_rank[rank], dtype=torch.int64
                    ).to(device=device)
                    flag_pointers = torch.tensor(
                        flag_pointers_per_rank[rank], dtype=torch.int64
                    ).to(device=device)
                    states_list.append(state)
                    mailboxes_list.append(
                        CollectiveMailbox(
                            rank=rank,
                            device=device,
                            data_ptrs=data_pointers,
                            flag_ptrs=flag_pointers,
                            state=state,
                            specs=self._specs,
                            timeout_ns=timeout_nanoseconds,
                            allow_unvalidated=allow_unvalidated,
                        )
                    )
                states = tuple(states_list)
                mailboxes = tuple(mailboxes_list)

            # Anchor RAII sync-or-leak ownership BEFORE synchronizing or launching warmup kernels.
            guard = _core.DeviceSynchronizeGuard(
                self._runtime._raw,
                list(self._device_ids),
                [*host_buffers, *vram_data, *vram_flags, *states, *mailboxes],
            )
            # Ensure initial zeroing and pointer tables are globally visible to any non-default stream.
            self._synchronize_all_devices()
            if warmup:
                self._warmup_mailboxes(mailboxes, "all", (torch.bfloat16,), include_unaligned=False)
            self._open = _OpenGroup(
                mailboxes=mailboxes,
                states=states,
                vram_flags=vram_flags,
                host_buffers=host_buffers,
                host_flags=host_flags,
                guard=guard,
            )
        except BaseException:
            if guard is None and host_buffers:
                with suppress(BaseException):
                    _close_host_buffers(host_buffers)
            raise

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
        return self._open is None

    @property
    def mailboxes(self) -> tuple[CollectiveMailbox, ...]:
        return self._require_open().mailboxes

    def __len__(self) -> int:
        return len(self._devices)

    def __getitem__(self, rank: int) -> CollectiveMailbox:
        return self.get_mailbox(rank)

    def __iter__(self) -> Iterator[CollectiveMailbox]:
        return iter(self.mailboxes)

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.close()

    def _require_open(self) -> _OpenGroup:
        if self._open is None:
            raise RuntimeError("CollectiveGroup has been closed.")
        return self._open

    def _synchronize_all_devices(self) -> None:
        run_best_effort(partial(self._runtime.synchronize_device, device_id) for device_id in self._device_ids)

    def _warmup_mailboxes(
        self,
        mailboxes: tuple[CollectiveMailbox, ...],
        operations: Sequence[CollectiveOp] | Literal["all"],
        dtypes: Sequence[torch.dtype],
        *,
        include_unaligned: bool,
    ) -> None:
        for mailbox in mailboxes:
            mailbox.warmup(ops=operations, dtypes=dtypes, include_unaligned=include_unaligned)
        self._synchronize_all_devices()

    def get_mailbox(self, rank: int) -> CollectiveMailbox:
        """Return the validated :class:`CollectiveMailbox` for `rank`."""
        mailboxes = self._require_open().mailboxes
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError(f"rank must be an int, got {type(rank).__name__}.")
        if not (0 <= rank < len(mailboxes)):
            raise IndexError(f"rank {rank} out of range for world_size={len(mailboxes)}.")
        return mailboxes[rank]

    def warmup_only(self, rank: int) -> AbstractContextManager[None]:
        """Context manager compiling fused/mailbox Triton kernels on `rank` without launching."""
        return self.get_mailbox(rank).warmup_only()

    def warmup(
        self,
        operations: Sequence[CollectiveOp] | Literal["all"] = "all",
        *,
        dtypes: Sequence[torch.dtype] = (torch.bfloat16,),
        include_unaligned: bool = False,
    ) -> None:
        """Precompile plain collective Triton modules on all ranks and synchronize all devices."""
        open_group = self._require_open()
        self._warmup_mailboxes(open_group.mailboxes, operations, dtypes, include_unaligned=include_unaligned)

    def flush_stream(self, rank: int, stream: int | None = None) -> None:
        """Submit queued GPU commands on Windows WDDM (no-op on Linux or during graph capture)."""
        device = self.get_mailbox(rank).device
        resolved_stream = None if stream is None else require_int(stream, "stream")
        if not self._requires_host_stream_flush:
            return
        # Switch active device so stream 0 (default stream) always queries `rank`'s GPU.
        with enter_device_context(
            device, enabled=self._runtime.backend != "fake" and torch.cuda.is_available()
        ):
            handle = get_current_stream_handle(device) if resolved_stream is None else resolved_stream
            if not self._runtime.is_stream_capturing(handle):
                self._runtime.is_stream_complete(handle)

    def read_poisoned_ranks(self) -> tuple[int, ...]:
        """Synchronize all ranks and return indices whose timeout poison latch is nonzero."""
        open_group = self._require_open()
        self._synchronize_all_devices()
        return tuple(
            rank for rank, mailbox in enumerate(open_group.mailboxes) if int(mailbox.status.item()) != 0
        )

    def reset(self) -> None:
        """Synchronize every rank and zero all state and flag buffers after a timeout/poison fault.

        Step-boundary operation: callers must stop submitting new collectives on worker threads
        before calling `reset()`.
        """
        open_group = self._require_open()
        self._synchronize_all_devices()
        with torch.inference_mode(False):
            for state in open_group.states:
                state.zero_()
            for flag_buffer in open_group.vram_flags:
                flag_buffer.zero_()
        for host_flag_buffer in open_group.host_flags:
            host_flag_buffer.zero()
        self._synchronize_all_devices()

    def close(self) -> None:
        """Synchronize every participating GPU and release all mailbox buffers (idempotent).

        Step-boundary operation: callers must stop submitting new collectives on worker threads
        before calling `close()`. If device synchronization fails (for example, when called
        during CUDA/HIP Graph capture), ownership of all backing buffers is retained and the
        group remains open so the caller can retry `close()` once GPU work has quiesced.
        """
        open_group = self._open
        if open_group is None:
            return
        open_group.guard.close()
        self._open = None
        _close_host_buffers(open_group.host_buffers)
