"""Internal GPU-indexed slice loader over `HostStore`, `HostMailbox`, and `SlotDirectory`."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.cache import SlotDirectory
from torch import nn

from ._packing import (
    align_up,
    compute_allocated_device_bytes,
    enter_prefetch_scope,
    require_positive_int,
    run_best_effort,
    set_targets,
    synchronize_if_live_cuda,
)
from ._slice_layout import (
    BoundSliceWeight,
    SliceLayout,
    SliceModuleSpan,
    SliceTarget,
    ValidatedSlice,
    build_layout_grouping_key,
    build_weight_views,
    validate_resident_slices,
    validate_slice_module,
)
from ._slice_rebalance import (
    DEFAULT_TIER_TOLERANCE,
    SliceBudgetConfig,
    build_budget_config,
    compute_offload_vram_bytes,
    compute_scratch_stride_bytes,
    group_tiers,
    pack_device_offsets,
    plan_strided_resident_slices,
    plan_tier_num_resident,
    plan_tier_rebalance,
)
from ._slice_runtime import SliceOffloadRuntime, SlicePass, SliceStorageIds, open_offload_runtime
from ._staging import (
    EntryGuard,
    compute_mailbox_max_entries,
    compute_mailbox_vram_bytes,
    enter_device_context,
    get_current_stream_handle,
    is_current_stream_capturing,
)
from .host_store import HostStore

_DEFAULT_DECAY = 0.99

__all__ = [
    "SliceBinding",
    "SliceLoader",
    "SlicePass",
    "build_slice_loaders",
    "validate_resident_slices",
]


@dataclass(frozen=True)
class SliceBinding:
    loader: SliceLoader
    span: SliceModuleSpan


@dataclass(frozen=True)
class _LoadedSlices:
    """Cohesive loaded GPU/mailbox state for `SliceLoader` (`None` when unloaded)."""

    device_slabs: tuple[torch.Tensor, ...]  # (device_fixed, *device_payloads)
    device_offsets: tuple[torch.Tensor, ...]
    views: Mapping[str, torch.Tensor]
    views_by_span: Mapping[SliceModuleSpan, Mapping[str, torch.Tensor]]
    offload: SliceOffloadRuntime | None
    vram_bytes: int
    initial_resident_slices: frozenset[int] = frozenset()


class SliceLoader:
    """Self-contained cross-layer GPU-indexed slice loader over `HostStore` + `SlotDirectory`."""

    def __init__(
        self,
        store: HostStore,
        layout: SliceLayout,
        validated: Sequence[ValidatedSlice],
        *,
        device: torch.device,
        max_active: int,
        guard: EntryGuard,
        module_targets: Sequence[tuple[SliceModuleSpan, tuple[SliceTarget, ...]]],
        resident_ids: Sequence[int] = (),
    ) -> None:
        self.store, self.device, self.layout = store, device, layout
        self._guard = guard
        self._module_targets = tuple(module_targets)
        self.num_slices = len(validated)
        num_modules = require_positive_int(len(self._module_targets), "module_targets")
        self._decay = _DEFAULT_DECAY ** (1.0 / num_modules)
        effective_max_active = min(require_positive_int(max_active, "max_active"), self.num_slices)
        max_control_slices = max(
            effective_max_active, min(max(span.num_slices for span, _ in self._module_targets), self.num_slices)
        )
        self._slice_payload_stride_bytes = tuple(entry.payload_stride_bytes for entry in validated)
        self._slice_payload_bytes = tuple(
            tuple(source.nbytes for source in entry.payload_sources) for entry in validated
        )
        tiers = group_tiers(validated, tolerance=DEFAULT_TIER_TOLERANCE, resident_ids=resident_ids)
        self._fixed_entry_ids: list[int] = []
        self._payload_entry_ids: list[list[int]] = []
        self._state: _LoadedSlices | None = None
        self._active_stream: str | None = None
        self._closed = False
        try:
            for validated_slice in validated:
                fixed_id = store._register_packed_record(
                    layout.record_stride_bytes, validated_slice.fixed_fields
                )
                self._fixed_entry_ids.append(fixed_id)
                self._guard.track_entries((fixed_id,))
                if layout.num_offset_tables:
                    payload_ids = [store._register(src) for src in validated_slice.payload_sources]
                    self._payload_entry_ids.append(payload_ids)
                    self._guard.track_entries(payload_ids)
            min_entry_bytes = align_up(max(layout.record_stride_bytes, 64), 64) + sum(
                align_up(max(min(s[t] for s in self._slice_payload_stride_bytes), 64), 64)
                for t in range(layout.num_offset_tables)
            )
            mailbox_control_bytes = 2 * compute_mailbox_vram_bytes(
                compute_mailbox_max_entries(effective_max_active, entry_bytes=min_entry_bytes, num_rings=2),
                1 + layout.num_offset_tables,
            )
            self._budget = build_budget_config(
                self.num_slices,
                layout,
                tiers,
                self._slice_payload_stride_bytes,
                max_active=effective_max_active,
                max_control_slices=max_control_slices,
                mailbox_control_bytes=mailbox_control_bytes,
            )
        except BaseException:
            self._fixed_entry_ids.clear()
            self._payload_entry_ids.clear()
            self._closed = True
            raise

    @property
    def budget(self) -> SliceBudgetConfig:
        return self._budget

    def plan_tier_num_resident(self, budget: int | None) -> tuple[int, ...] | None:
        return plan_tier_num_resident(self._budget, budget)

    @property
    def full_vram_bytes(self) -> int:
        return self._budget.full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._budget.min_vram_bytes

    def compute_vram_bytes(self, plan: Sequence[int] | None) -> int:
        return self._budget.full_vram_bytes if plan is None else compute_offload_vram_bytes(self._budget, plan)

    @property
    def vram_bytes(self) -> int:
        return 0 if self._state is None else self._state.vram_bytes

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.offload is not None

    @property
    def has_active_stream(self) -> bool:
        return self._active_stream is not None

    @property
    def active_stream_label(self) -> str:
        return self._active_stream or "stream_slices()"

    def validate_offload_device(self) -> None:
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )

    @property
    def current_tier_num_resident(self) -> tuple[int, ...] | None:
        return None if self._state is None or self._state.offload is None else self._state.offload.tier_num_resident

    @property
    def can_rebalance(self) -> bool:
        return (
            self.device.type == "cuda"
            and self._state is not None
            and self._state.offload is not None
            and len(self._budget.rebalanceable_tier_indices) >= 2
        )

    def plan_rebalance(self, budget: int) -> tuple[tuple[int, ...], list[int]] | None:
        state = self._state
        if state is None or state.offload is None or not self.can_rebalance:
            return None
        return plan_tier_rebalance(
            self._budget,
            state.offload.tier_num_resident,
            state.offload.directory.ewma.detach().cpu().tolist(),
            self._slice_payload_bytes,
            budget=budget,
        )

    def release_for_rebalance(self) -> SlotDirectory:
        state = self._state
        assert state is not None
        assert state.offload is not None
        old_directory = state.offload.directory
        self.unload(cool=False)
        return old_directory

    def _populate_slots(
        self,
        device_slabs: Sequence[torch.Tensor],
        device_offsets_host: Sequence[Sequence[int]],
        slice_ids: Sequence[int],
        slot_indices: Sequence[int],
    ) -> None:
        if not slice_ids or self.device.type == "meta" or type(device_slabs[0]) is not torch.Tensor:
            return
        stride = self.layout.record_stride_bytes
        transfers: list[tuple[torch.Tensor, list[int], list[int]]] = [
            (
                device_slabs[0],
                [self._fixed_entry_ids[s] for s in slice_ids],
                [slot * stride for slot in slot_indices],
            ),
            *(
                (
                    slab,
                    [self._payload_entry_ids[s][t] for s in slice_ids],
                    [device_offsets_host[t][slot] for slot in slot_indices],
                )
                for t, slab in enumerate(device_slabs[1:])
            ),
        ]
        cooled: list[int] = []
        try:
            for destination, entry_ids, offsets in transfers:
                if self.device.type == "cpu":
                    self.store._read_cpu_region(entry_ids, destination, offsets)
                else:
                    stream = get_current_stream_handle(self.device)
                    base_pointer = int(destination.data_ptr())
                    self.store._transfer_batch_to_gpu(
                        entry_ids,
                        [base_pointer + off for off in offsets],
                        stream=stream,
                        device=destination.device,
                        guard=self._guard,
                        keep_alive=(destination,),
                        synchronize=True,
                    )
                    cooled.extend(entry_ids)
        finally:
            if cooled:
                self.store._cool_entries(cooled)

    def _allocate_slabs(
        self, num_slots: int, payload_plans: Sequence[tuple[tuple[int, ...], int]]
    ) -> tuple[
        tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[tuple[int, ...], ...], Mapping[str, torch.Tensor]
    ]:
        device_offsets_host = tuple(offsets for offsets, _ in payload_plans)
        with torch.inference_mode(False):
            # Zero-init CPU slabs so Rust `&mut [u8]` never observes uninitialized bytes.
            allocate = torch.zeros if self.device.type == "cpu" else torch.empty
            device_fixed = allocate(
                (num_slots, self.layout.record_stride_bytes), dtype=torch.uint8, device=self.device
            )
            device_payloads = tuple(
                allocate((total,), dtype=torch.uint8, device=self.device) for _, total in payload_plans
            )
            device_offsets = tuple(
                torch.tensor(offs, dtype=torch.int64, device=self.device) for offs in device_offsets_host
            )
            views = build_weight_views(
                device_fixed, self.layout, payload_slabs=device_payloads, slot_offsets=device_offsets
            )
        return (device_fixed, *device_payloads), device_offsets, device_offsets_host, views

    def _build_views_by_span(
        self,
        device_slabs: tuple[torch.Tensor, ...],
        device_offsets: tuple[torch.Tensor, ...],
        views: Mapping[str, torch.Tensor],
        *,
        is_offloaded: bool,
    ) -> Mapping[SliceModuleSpan, Mapping[str, torch.Tensor]]:
        result: dict[SliceModuleSpan, Mapping[str, torch.Tensor]] = {}
        with torch.inference_mode(False):
            for span, _ in self._module_targets:
                if span in result:
                    continue
                if is_offloaded:
                    base = views
                else:
                    start, end = span.slice_offset, span.slice_offset + span.num_slices
                    base = (
                        views
                        if start == 0 and end == self.num_slices
                        else build_weight_views(
                            device_slabs[0][start:end],
                            self.layout,
                            payload_slabs=device_slabs[1:],
                            slot_offsets=tuple(offset[start:end] for offset in device_offsets),
                        )
                    )
                result[span] = (
                    MappingProxyType({**base, **{alias: base[canonical] for alias, canonical in span.aliases}})
                    if span.aliases
                    else base
                )
        return MappingProxyType(result)

    def _load_all_vram(self) -> _LoadedSlices:
        payload_plans = [
            (tuple(offs[:-1]), offs[-1])
            for t in range(self.layout.num_offset_tables)
            for offs in (list(itertools.accumulate((s[t] for s in self._slice_payload_stride_bytes), initial=0)),)
        ]
        device_slabs, device_offsets, device_offsets_host, views = self._allocate_slabs(
            self.num_slices, payload_plans
        )
        all_ids = range(self.num_slices)
        self._populate_slots(device_slabs, device_offsets_host, all_ids, all_ids)
        views_by_span = self._build_views_by_span(device_slabs, device_offsets, views, is_offloaded=False)
        return _LoadedSlices(
            device_slabs,
            device_offsets,
            views,
            views_by_span,
            None,
            compute_allocated_device_bytes((*device_slabs, *device_offsets)),
        )

    def _load_offloaded(
        self,
        tier_num_resident: tuple[int, ...],
        *,
        resident_slices: Sequence[int] | None = None,
        previous_directory: SlotDirectory | None = None,
    ) -> _LoadedSlices:
        self.validate_offload_device()
        config = self._budget
        num_tables = self.layout.num_offset_tables
        total_resident = sum(tier_num_resident)
        resident_list = (
            list(resident_slices)
            if resident_slices is not None
            else plan_strided_resident_slices(
                config.tiers, tier_num_resident, tuple(span for span, _ in self._module_targets)
            )
        )
        scratch_strides = compute_scratch_stride_bytes(config.tiers, tier_num_resident, num_tables)
        payload_plans = [
            pack_device_offsets(
                config.tiers,
                tier_num_resident,
                table_index,
                slice_payload_stride_bytes=self._slice_payload_stride_bytes,
                num_tail_slots=config.max_active,
                tail_stride_bytes=scratch_strides[table_index],
            )
            for table_index in range(num_tables)
        ]
        slice_tier: list[int] | None = None
        if config.has_slice_tier:
            slice_tier = [-1] * self.num_slices
            for tier_index, (tier, num_resident) in enumerate(zip(config.tiers, tier_num_resident, strict=True)):
                if not tier.always_resident and num_resident < tier.num_slices:
                    for slice_id in tier.slice_ids:
                        slice_tier[slice_id] = tier_index

        device_slabs, device_offsets, device_offsets_host, views = self._allocate_slabs(
            total_resident + config.max_active, payload_plans
        )
        with torch.inference_mode(False):
            directory = SlotDirectory.empty(
                num_items=self.num_slices,
                num_resident=total_resident,
                num_scratch=config.max_active,
                policy="ewma",
                device=self.device,
                initial_resident_items=resident_list,
                tier_resident_counts=tier_num_resident if len(config.tiers) > 1 else None,
                item_tier=slice_tier,
            )
            if previous_directory is not None:
                directory.copy_scores_from_(previous_directory)
        self._populate_slots(device_slabs, device_offsets_host, resident_list, range(total_resident))
        runtime = open_offload_runtime(
            self.store,
            self.device,
            self._guard,
            config,
            SliceStorageIds(self._fixed_entry_ids, self._payload_entry_ids, self._slice_payload_bytes),
            tier_num_resident,
            scratch_strides,
            directory,
            device_slabs,
            device_offsets,
        )
        try:
            synchronize_if_live_cuda(self.device, device_slabs[0])
            vram = (
                compute_allocated_device_bytes(
                    (
                        *device_slabs,
                        *device_offsets,
                        *(tensor for tensor in runtime.slice_bytes_gpu if tensor is not None),
                        runtime.fetch_slices_gpu,
                        runtime.destination_slots_gpu,
                        runtime.num_operations_gpu,
                        *runtime.wave_maps,
                        *directory.directory_tensors(),
                        directory.item_tier,
                    )
                )
                + runtime.mailbox.vram_bytes
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                runtime.close()
            raise
        views_by_span = self._build_views_by_span(device_slabs, device_offsets, views, is_offloaded=True)
        return _LoadedSlices(
            device_slabs, device_offsets, views, views_by_span, runtime, vram, frozenset(resident_list)
        )

    def _install_views(self) -> None:
        with torch.inference_mode(False):
            for span, relative_targets in self._module_targets:
                views = self.get_views(span)
                for relative_name, targets, _, _ in relative_targets:
                    set_targets(targets, views[relative_name])

    def _restore_meta(self) -> None:
        with torch.inference_mode(False):
            for _, relative_targets in self._module_targets:
                for _, targets, shape, dtype in relative_targets:
                    set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))

    def load(
        self,
        tier_num_resident: tuple[int, ...] | None,
        *,
        resident_slices: Sequence[int] | None = None,
        previous_directory: SlotDirectory | None = None,
    ) -> None:
        self.unload(cool=previous_directory is None)
        self._state = (
            self._load_all_vram()
            if tier_num_resident is None
            else self._load_offloaded(
                tier_num_resident, resident_slices=resident_slices, previous_directory=previous_directory
            )
        )
        try:
            self._install_views()
        except BaseException:
            with contextlib.suppress(BaseException):
                self.unload()
            raise

    def collect_all_entry_ids(self) -> list[int]:
        return list(self._fixed_entry_ids) + [eid for row in self._payload_entry_ids for eid in row]

    def collect_offloaded_entry_groups(self) -> list[list[int]]:
        """Return per-offloaded-slice entry groups (excluding VRAM-resident slices) in layer order."""
        if self._state is None or self._state.offload is None:
            return []
        resident = self._state.initial_resident_slices
        has_payload = bool(self._payload_entry_ids)
        return [
            [self._fixed_entry_ids[i], *self._payload_entry_ids[i]] if has_payload else [self._fixed_entry_ids[i]]
            for i in range(self.num_slices)
            if i not in resident
        ]

    def _synchronize_cuda_streams(self, state: _LoadedSlices) -> None:
        if self.device.type == "cuda":
            with enter_device_context(self.device):
                torch.cuda.current_stream(self.device).synchronize()
                if state.offload is not None and state.offload.streams is not None:
                    state.offload.streams.copy_stream.synchronize()

    def drain(self) -> None:
        state = self._state
        if self._closed or state is None:
            return
        steps: list[Callable[[], None]] = []
        if state.offload is not None:
            steps.append(state.offload.drain)
        if self.device.type == "cuda":
            steps.append(lambda: self._synchronize_cuda_streams(state))
        if steps:
            run_best_effort(steps)

    def unload(self, *, cool: bool = True) -> None:
        state = self._state
        if state is None:
            return

        quiesced = True

        def _close_offload() -> None:
            nonlocal quiesced
            assert state.offload is not None
            try:
                state.offload.close()
            except BaseException:
                quiesced = False
                raise

        def _sync_streams() -> None:
            nonlocal quiesced
            try:
                self._synchronize_cuda_streams(state)
            except BaseException:
                quiesced = False
                raise

        def _reset_state() -> None:
            if not quiesced:
                return
            self._state = None
            self._restore_meta()
            if cool and not self._closed and self.device.type != "meta":
                self.store._cool_entries(self.collect_all_entry_ids())

        steps: list[Callable[[], object]] = [_sync_streams, _reset_state]
        if state.offload is not None:
            steps.insert(0, _close_offload)
        run_best_effort(steps)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.unload()
        finally:
            self._closed = True
            self._fixed_entry_ids.clear()
            self._payload_entry_ids.clear()

    def get_views(self, span: SliceModuleSpan) -> Mapping[str, torch.Tensor]:
        """Return zero-copy views for a module (`[span.num_slices, ...]` all-VRAM; `[total_slots, ...]` offloaded)."""
        state = self._state
        assert state is not None
        return state.views_by_span[span]

    @contextlib.contextmanager
    def _open_stream_scope(
        self, label: str, span: SliceModuleSpan
    ) -> Generator[
        tuple[Mapping[str, torch.Tensor], SliceOffloadRuntime | None, bool, torch.cuda.Stream | None]
    ]:
        state = self._state
        assert state is not None
        if self._active_stream is not None:
            raise RuntimeError(f"Cannot nest {label} while {self._active_stream} is active.")
        self._active_stream = label
        capturing = False
        entering_stream: torch.cuda.Stream | None = None
        runtime = state.offload
        exception_active = False
        try:
            views = self.get_views(span)
            if runtime is not None:
                capturing = is_current_stream_capturing(self.store.runtime, self.device)
                entering_stream = runtime.stream_tracker.enter(capturing=capturing)
            yield views, runtime, capturing, entering_stream
        except BaseException as exc:
            exception_active = not isinstance(exc, GeneratorExit)
            raise
        finally:
            try:
                if runtime is not None:
                    runtime.stream_tracker.finish(
                        entering_stream, capturing=capturing, exception_active=exception_active
                    )
            finally:
                self._active_stream = None

    def stream_slices(
        self, span: SliceModuleSpan, ids: torch.Tensor, *, promote: bool = True
    ) -> Iterator[SlicePass]:
        with self._open_stream_scope("stream_slices()", span) as (views, runtime, capturing, stream):
            if runtime is None:
                yield views, ids, None, False
                return
            yield from runtime.stream_passes(
                span,
                views,
                ids,
                max_active=self._budget.max_active,
                promote=promote,
                decay=self._decay,
                capturing=capturing,
                compute_stream=stream,
            )

    @contextlib.contextmanager
    def prefetch_slices(
        self, span: SliceModuleSpan, ids: torch.Tensor, *, promote: bool = True
    ) -> Generator[Callable[[], Iterator[SlicePass]]]:
        with self._open_stream_scope("prefetch_slices()", span) as (views, runtime, capturing, stream):
            if runtime is None:
                with enter_prefetch_scope(
                    lambda: iter(((views, ids, None, False),)),
                    label="prefetch_slices()",
                    take_label="take_slices()",
                ) as take:
                    yield take
                return
            with runtime.prefetch_passes(
                span,
                views,
                ids,
                max_active=self._budget.max_active,
                promote=promote,
                decay=self._decay,
                capturing=capturing,
                compute_stream=stream,
            ) as take:
                yield take


def build_slice_loaders(
    store: HostStore,
    device: torch.device,
    expanded_slices: Sequence[tuple[nn.Module, str]],
    slice_weights: Sequence[Sequence[BoundSliceWeight]],
    *,
    max_active: int,
    resident_slices: tuple[int, ...],
    guard: EntryGuard,
) -> tuple[list[SliceLoader], dict[int, SliceBinding], set[str]]:
    """Validate, unbind, group by layout, and construct `SliceLoader`s + module bindings."""
    if not expanded_slices:
        return [], {}, set()
    parameter_names: set[str] = set()
    grouped: dict[
        tuple[object, ...],
        tuple[
            SliceLayout,
            list[tuple[nn.Module, list[ValidatedSlice], tuple[SliceTarget, ...], tuple[tuple[str, str], ...]]],
        ],
    ] = {}
    for (slice_module, slice_path), bound_weights in zip(expanded_slices, slice_weights, strict=True):
        layout, module_validated, relative_targets, aliases = validate_slice_module(
            slice_path, bound_weights, resident_slices, parameter_names
        )
        grouped.setdefault(build_layout_grouping_key(layout), (layout, []))[1].append(
            (slice_module, module_validated, relative_targets, aliases)
        )

    loaders: list[SliceLoader] = []
    bindings: dict[int, SliceBinding] = {}
    try:
        for group_layout, module_group in grouped.values():
            loader_validated: list[ValidatedSlice] = []
            loader_resident_ids: list[int] = []
            module_records: list[tuple[nn.Module, SliceModuleSpan, tuple[SliceTarget, ...]]] = []
            for slice_module, module_validated, relative_targets, aliases in module_group:
                offset, num_slices = len(loader_validated), len(module_validated)
                loader_validated.extend(module_validated)
                loader_resident_ids.extend(offset + pos for pos in resident_slices)
                span = SliceModuleSpan(offset, num_slices, num_slices - len(resident_slices), aliases)
                module_records.append((slice_module, span, relative_targets))
            loader = SliceLoader(
                store,
                group_layout,
                loader_validated,
                device=device,
                max_active=max_active,
                resident_ids=loader_resident_ids,
                guard=guard,
                module_targets=[(span, targets) for _, span, targets in module_records],
            )
            loaders.append(loader)
            for slice_module, span, _ in module_records:
                bindings[id(slice_module)] = SliceBinding(loader, span)
    except BaseException:
        for loader in loaders:
            with contextlib.suppress(BaseException):
                loader.close()
        raise
    return loaders, bindings, parameter_names
