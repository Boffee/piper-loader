"""Module-first `ModelLoader` coordinating blocks, slice loaders, and disk-backed tables."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

import torch
from torch import nn

from ._adapters import AdapterPlan, plan_adapters
from ._blocks import BlockLoader, unwrap_module
from ._model_binding import (
    OffloadConfig,
    WeightMapping,
    bind_model,
    collect_module_slice_views,
    normalize_module_targets,
    plan_vram_budget,
)
from ._packing import (
    require_bool,
    require_nonnegative_int,
    require_positive_int,
    run_best_effort,
    validate_id_tensor,
)
from ._slices import SliceLoader, validate_resident_slices
from ._tables import (
    TableEntry,
    TableLoader,
    TableStats,
    evaluate_standalone_table_module,
    validate_table_ids,
    yield_one_shot_rows,
)
from .adapters import Adapter, AdapterStrength
from .host_store import HostStore, resolve_device

_DEFAULT_NUM_BLOCK_BUFFERS = 2

__all__ = [
    "BlockStats",
    "ModelLoader",
    "TableStats",
    "WeightMapping",
    "lookup_rows",
    "prefetch_rows",
    "stream_blocks",
    "stream_rows",
    "stream_slices",
    "use_block",
]


@dataclass(frozen=True)
class BlockStats:
    """Block streaming buffer counters for :class:`ModelLoader`."""

    hits: int
    misses: int
    prefetches: int
    evictions: int


class _SubLoader(Protocol):
    """Shared VRAM sizing, active-stream, drain, and teardown contract for ModelLoader engines."""

    @property
    def full_vram_bytes(self) -> int: ...
    @property
    def min_vram_bytes(self) -> int: ...
    @property
    def vram_bytes(self) -> int: ...
    @property
    def is_offloaded(self) -> bool: ...
    @property
    def has_active_stream(self) -> bool: ...
    @property
    def active_stream_label(self) -> str: ...
    def drain(self) -> None: ...
    def unload(self) -> None: ...
    def close(self) -> None: ...


class ModelLoader[M: nn.Module = nn.Module]:
    """Module-first weight loader with hybrid VRAM residency, `max_vram_bytes`, and `unload()`.

    Walks `model.named_modules()` once at construction to bind only keys present
    in `weights` (plus `{key: None}` for adapter-materialized `meta` placeholders) with
    zero hidden `nn.Module` hooks or `ContextVar` state:

    - Parameters/buffers outside `offload_blocks`, `offload_slices`, and
      `offload_tables` stay resident while loaded.
    - Offloaded blocks stay resident in order up to `max_vram_bytes` and stream only
      the overflow through reusable per-layout ping-pong GPU buffers via
      :func:`stream_blocks` and :func:`use_block` (including CUDA/HIP Graph
      capture via `HostMailbox`).
    - Modules in `offload_slices` auto-group by layout into GPU-indexed EWMA
      slice loaders (auto-excluded from enclosing `offload_blocks`) backed by
      `HostStore` + `HostMailbox` + `SlotDirectory`, accessed via
      :func:`stream_slices`. `resident_slices` specifies slice indices kept
      permanently resident in VRAM.
    - Modules in `offload_tables` bind a unified table loader (auto-excluded
      from enclosing `offload_blocks`) that always streams rows from shared
      `S3FifoRowCache` / Direct NVMe via single-stream `HostMailbox` regardless of
      `max_vram_bytes`, accessed via :func:`stream_rows`, :func:`lookup_rows`, and
      :func:`prefetch_rows` (omit a table from `offload_tables` to keep it resident
      in VRAM).
    - `load(max_vram_bytes=None)` keeps all non-table weights (including
      `offload_blocks` and `offload_slices`) resident on `device` while keeping
      `offload_tables` offloaded (100% CUDA/HIP Graph safe).
    - `unload()` frees all GPU weight buffers, releases idle table staging/VRAM,
      and restores `meta` placeholders while keeping registered records warm in
      `HostStore` RAM.
    - `close()` (also invoked on `with` exit) unloads GPU buffers, closes
      `offload_tables`, and unregisters private CPU entry IDs.
    - Each `ModelLoader` owns one `nn.Module` instance; for single-process
      multi-GPU execution, create one `ModelLoader` per GPU replica sharing one
      :class:`HostStore`.
    """

    def __init__(  # noqa: PLR0913 - unified ModelLoader front-door configuration
        self,
        model: M,
        weights: WeightMapping,
        *,
        store: HostStore,
        device: torch.device | str = "cuda",
        offload_blocks: Sequence[nn.Module] = (),
        offload_slices: Sequence[nn.Module] = (),
        offload_tables: Sequence[nn.Module] = (),
        num_block_buffers: int = _DEFAULT_NUM_BLOCK_BUFFERS,
        max_active_slices: int = 8,
        resident_slices: Sequence[int] = (),
        max_table_cache_bytes: int = 0,
    ) -> None:
        self._num_block_buffers = require_positive_int(num_block_buffers, "num_block_buffers")
        config = OffloadConfig(
            offload_blocks=offload_blocks,
            offload_slices=offload_slices,
            offload_tables=offload_tables,
            max_active_slices=require_positive_int(max_active_slices, "max_active_slices"),
            resident_slices=validate_resident_slices(resident_slices),
            max_table_cache_bytes=require_nonnegative_int(
                max_table_cache_bytes, "max_table_cache_bytes"
            ),
        )
        self._model: M = model
        self.store = store
        self.device = resolve_device(device)
        if store.runtime.backend == "fake" and self.device.type == "cuda":
            raise ValueError(
                f"ModelLoader cannot target CUDA/HIP device {self.device} on a fake HostStore."
            )

        self._guard = store._create_guard(self.device)
        self._blocks = BlockLoader(
            store,
            self.device,
            num_block_buffers=self._num_block_buffers,
            guard=self._guard,
        )
        self._adapter_plan = AdapterPlan(version=0, per_parameter={})
        self._adapter_version_sequence = 0
        self._max_vram_bytes: int | None = None
        self._loaded = self._closed = False

        try:
            bound = bind_model(model, weights, config, blocks=self._blocks, guard=self._guard)
        except BaseException:
            self._closed = True
            raise

        self._slice_loaders = bound.slice_loaders
        self._slices_by_module_id = bound.slices_by_module_id
        self._slice_parameter_names = bound.slice_parameter_names
        self._table_loader = bound.table_loader
        self._table_parameter_names = bound.table_parameter_names
        self._known_model_modules = bound.known_model_modules
        self._known_parameters = bound.known_parameters
        self._parameter_aliases = bound.parameter_aliases
        self._sub_loaders: tuple[_SubLoader, ...] = (
            self._blocks,
            *self._slice_loaders,
            *((self._table_loader,) if self._table_loader is not None else ()),
        )

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def model(self) -> M:
        return self._model

    @property
    def full_vram_bytes(self) -> int:
        return sum(sub.full_vram_bytes for sub in self._sub_loaders)

    @property
    def min_vram_bytes(self) -> int:
        return sum(sub.min_vram_bytes for sub in self._sub_loaders)

    @property
    def vram_bytes(self) -> int:
        return 0 if not self._loaded else sum(sub.vram_bytes for sub in self._sub_loaders)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        return any(sub.is_offloaded for sub in self._sub_loaders)

    @property
    def num_resident_blocks(self) -> int:
        return self._blocks.num_resident_blocks

    @property
    def num_streamed_blocks(self) -> int:
        return self._blocks.num_streamed_blocks

    @property
    def adapter_version(self) -> int:
        return self._adapter_plan.version

    @property
    def parameter_names(self) -> frozenset[str]:
        return frozenset(
            self._known_parameters | self._slice_parameter_names | self._table_parameter_names
        )

    @property
    def block_stats(self) -> BlockStats:
        self._require_open("block_stats")
        return BlockStats(**self._blocks.streamer.snapshot_stats())

    @property
    def table_stats(self) -> TableStats | None:
        """Aggregate runtime statistics for `offload_tables` (or `None` if none configured)."""
        self._require_open("table_stats")
        return None if self._table_loader is None else self._table_loader.stats

    # --- Internal coordination helpers --------------------------------------

    def _require_open(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"ModelLoader is closed; cannot call {operation}().")

    def _require_idle(self, operation: str) -> None:
        for sub in self._sub_loaders:
            if sub.has_active_stream:
                raise RuntimeError(
                    f"Cannot call ModelLoader.{operation}() while {sub.active_stream_label} is active."
                )

    def _require_not_capturing(self, operation: str) -> None:
        if self.device.type != "cuda":
            return
        with torch.cuda.device(self.device):
            stream = int(torch.cuda.current_stream(self.device).cuda_stream)
            if self.store.runtime.is_stream_capturing(stream):
                raise RuntimeError(
                    f"Cannot call ModelLoader.{operation}() during CUDA/HIP Graph capture."
                )

    def _reserve_pinned_for_offloaded(self) -> None:
        """Pre-grow pinned RAM chunks for offloaded blocks/slices so `MailboxStager` workers
        can utilize the full pinned budget without invoking `register_host` during capture/replay."""
        if self.device.type == "meta":
            return
        if not (self._blocks.is_offloaded or any(loader.is_offloaded for loader in self._slice_loaders)):
            return
        entry_ids = self._blocks.collect_all_entry_ids() + self._adapter_plan.collect_entry_ids()
        for loader in self._slice_loaders:
            entry_ids.extend(loader.collect_all_entry_ids())
        self.store._reserve_pinned_for(entry_ids)

    def _drain_gpu(self) -> None:
        # Drain every sub-loader independently so one sync failure never skips pending cleanup.
        run_best_effort(sub.drain for sub in self._sub_loaders)

    def _cool_plan_entries(
        self, plan: AdapterPlan, *, keep: AdapterPlan | None = None
    ) -> None:
        if self.device.type == "meta":
            return
        entry_ids = plan.collect_entry_ids()
        if keep is not None and entry_ids:
            keep_set = set(keep.collect_entry_ids())
            entry_ids = [entry_id for entry_id in entry_ids if entry_id not in keep_set]
        if entry_ids:
            self.store._cool_entries(entry_ids)

    def _release_gpu_state(self) -> None:
        steps: list[Callable[[], object]] = [*(sub.unload for sub in self._sub_loaders)]
        if self._loaded:
            steps.insert(0, lambda: self._cool_plan_entries(self._adapter_plan))
        try:
            run_best_effort(steps)
        finally:
            self._loaded = False
            self._max_vram_bytes = None

    def _clear_adapter_plan(self) -> None:
        self._adapter_plan = AdapterPlan(version=0, per_parameter={})

    # --- Public lifecycle API -----------------------------------------------

    def _resize_loaded(
        self,
        new_num_resident_blocks: int,
        new_slice_plans: Sequence[tuple[int, ...] | None],
    ) -> None:
        old_num_resident_blocks = self._blocks.num_resident_blocks
        changed_loaders = [
            index
            for index, (loader, new_plan) in enumerate(
                zip(self._slice_loaders, new_slice_plans, strict=True)
            )
            if loader.current_tier_num_resident != new_plan
        ]
        if new_num_resident_blocks == old_num_resident_blocks and not changed_loaders:
            return

        try:
            self._drain_gpu()
            # Free changed slices first (avoid 2x peak OOM).
            for index in changed_loaders:
                self._slice_loaders[index].unload()
            if new_num_resident_blocks != old_num_resident_blocks:
                self._blocks.resize(new_num_resident_blocks, plan=self._adapter_plan)
            for index in changed_loaders:
                self._slice_loaders[index].load(new_slice_plans[index])
        except BaseException:
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise

        self._reserve_pinned_for_offloaded()

    def load(self, *, max_vram_bytes: int | None = None) -> Self:
        """Load bound weights onto `self.device` (or live-resize VRAM in place if already loaded)."""
        self._require_open("load")
        budget = (
            None
            if max_vram_bytes is None
            else require_nonnegative_int(max_vram_bytes, "max_vram_bytes")
        )
        self._require_idle("load")

        num_resident_blocks, slice_plans = plan_vram_budget(
            self._blocks,
            self._slice_loaders,
            self._table_loader,
            budget,
            num_block_buffers=self._num_block_buffers,
        )
        if self._loaded and not self._blocks.needs_adapter_refresh:
            self._resize_loaded(num_resident_blocks, slice_plans)
            self._max_vram_bytes = budget
            return self

        try:
            if self._loaded:
                self._release_gpu_state()
            self._blocks.validate_all_cpu_slots()
            self._blocks.load(num_resident_blocks, plan=self._adapter_plan)
            for loader, plan in zip(self._slice_loaders, slice_plans, strict=True):
                loader.load(plan)
            if self._table_loader is not None:
                self._table_loader.load()
        except BaseException:
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise

        self._loaded = True
        self._max_vram_bytes = budget
        self._reserve_pinned_for_offloaded()
        return self

    def rebalance(self) -> bool:
        """Rebalance mixed-bitrate `offload_slices` VRAM tiers between turns using EWMA heat.

        Strictly a between-turn / idle operation (never called during forward or CUDA/HIP Graph
        capture). Single-tier uniform pools, all-VRAM models, unloaded loaders, and
        already-balanced multi-tier pools return `False` with zero VRAM reallocation (preserving
        captured CUDA/HIP Graph validity). Returns `True` when one or more slice pools repacked
        their VRAM slabs (callers must re-capture CUDA/HIP Graphs).
        """
        self._require_open("rebalance")
        self._require_idle("rebalance")
        self._require_not_capturing("rebalance")
        if not self._loaded or self._max_vram_bytes is None:
            return False
        if not any(loader.can_rebalance for loader in self._slice_loaders):
            return False

        self._drain_gpu()

        blocks_used = self._blocks.compute_vram_bytes(self._blocks.num_resident_blocks)
        tables_used = 0 if self._table_loader is None else self._table_loader.min_vram_bytes
        total_slice_budget = self._max_vram_bytes - blocks_used - tables_used
        current_used = [
            loader.compute_vram_bytes(loader.current_tier_num_resident)
            for loader in self._slice_loaders
        ]
        reserved = [
            max(used, loader.min_vram_bytes)
            for used, loader in zip(current_used, self._slice_loaders, strict=True)
        ]
        if sum(reserved) > total_slice_budget:
            reserved = list(current_used)
        slack = max(0, total_slice_budget - sum(reserved))

        plans: list[tuple[SliceLoader, tuple[int, ...], list[int]]] = []
        for loader, reservation in zip(self._slice_loaders, reserved, strict=True):
            if not loader.can_rebalance:
                continue
            loader_budget = min(reservation + slack, loader.full_vram_bytes - 1)
            planned = loader.plan_rebalance(loader_budget)
            if planned is None:
                continue
            new_resident, resident_slices = planned
            new_reservation = max(loader.compute_vram_bytes(new_resident), loader.min_vram_bytes)
            slack = max(0, slack - (new_reservation - reservation))
            plans.append((loader, new_resident, resident_slices))
        if not plans:
            return False

        released = []
        try:
            # Release old slabs across all repacking pools first to avoid 2x peak VRAM OOM,
            # keeping only the small SlotDirectory handles (~KB) for EWMA score continuity.
            released = [
                (loader, loader.release_for_rebalance(), new_resident, resident_slices)
                for loader, new_resident, resident_slices in plans
            ]
            while released:
                loader, old_directory, new_resident, resident_slices = released.pop(0)
                loader.load(
                    new_resident,
                    resident_slices=resident_slices,
                    previous_directory=old_directory,
                )
                del old_directory
        except BaseException:
            released.clear()
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise

        self._reserve_pinned_for_offloaded()
        return True

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
    ) -> None:
        """Configure or hot-swap active adapters across resident and streamed weights."""
        self._require_open("set_adapters")
        self._require_idle("set_adapters")
        old_plan = self._adapter_plan
        unsupported: dict[str, str] = {
            **dict.fromkeys(self._table_parameter_names, "offload_tables"),
            **dict.fromkeys(self._slice_parameter_names, "offload_slices"),
        }
        new_plan, new_plan_created = plan_adapters(
            adapters,
            strengths,
            store=self.store,
            known_parameters=frozenset(self._known_parameters),
            aliases=self._parameter_aliases,
            unsupported_parameters=unsupported or None,
            validate_value=self._blocks.validate_value_target,
            current_plan=old_plan,
            next_version=self._adapter_version_sequence + 1,
        )
        if new_plan_created and new_plan.owned_memory_entry_ids:
            self._guard.track_entries(new_plan.owned_memory_entry_ids)
        if not new_plan_created and not self._blocks.needs_adapter_refresh:
            return
        try:
            self._blocks.apply_adapter_change(
                new_plan,
                old_plan.affected_parameters | new_plan.affected_parameters,
                loaded=self._loaded,
            )
            self._adapter_plan = new_plan
            self._adapter_version_sequence = max(self._adapter_version_sequence, new_plan.version)
            if new_plan_created:
                self._cool_plan_entries(old_plan, keep=new_plan)
                self._guard.unregister_entries(old_plan.owned_memory_entry_ids)
                if self._loaded:
                    self._reserve_pinned_for_offloaded()
        except BaseException:
            if new_plan_created and self._adapter_plan is not new_plan:
                with contextlib.suppress(BaseException):
                    self._guard.unregister_entries(new_plan.owned_memory_entry_ids)
            raise

    def unload(self) -> None:
        """Free all GPU weight buffers, release idle table staging/VRAM, and restore `meta`."""
        if self._closed:
            return
        self._require_idle("unload")
        self._release_gpu_state()

    def close(self) -> None:
        """Unload GPU buffers, close `offload_tables`, and unregister private CPU entry IDs."""
        if self._closed:
            return
        self._require_idle("close")
        steps: list[Callable[[], object]] = [
            self._release_gpu_state,
            *(sub.close for sub in self._sub_loaders),
            self._clear_adapter_plan,
        ]
        try:
            run_best_effort(steps)
        except BaseException:
            self._guard.leak()
            raise
        finally:
            self._closed = True
        self._guard.unregister_all()

    def __enter__(self) -> Self:
        self._require_open("__enter__")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.close()

    @contextlib.contextmanager
    def _enter_module(
        self,
        module: nn.Module,
        *,
        prefetch_modules: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        self._require_open("use_block")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
        with self._blocks.streamer.enter_module(
            module,
            plan=self._adapter_plan,
            prefetch_modules=prefetch_modules,
            allow_capture_prefetch=allow_capture_prefetch,
        ):
            yield


@contextlib.contextmanager
def use_block(
    module: nn.Module,
    loader: ModelLoader | None,
    *,
    prefetch: nn.Module | Sequence[nn.Module] | None = None,
) -> Generator[None]:
    """Ensure `module` is staged on device for the duration of the `with` block.

    `prefetch` may be a single `nn.Module` or an explicit sequence (e.g. `list`/`tuple`)
    of modules to best-effort prefetch in order without evicting earlier targets in the
    same call. `nn.ModuleList` is rejected to avoid ambiguity with `stream_blocks(..., prefetch=...)`.
    """
    prefetch_modules = normalize_module_targets(
        prefetch, label="use_block(..., prefetch=...)", allow_module_list=False
    )
    if loader is None:
        yield
        return
    with loader._enter_module(module, prefetch_modules=prefetch_modules):
        yield


def stream_blocks[T: nn.Module](
    blocks: Iterable[T],
    loader: ModelLoader | None,
    *,
    prefetch: nn.Module | nn.ModuleList | Sequence[nn.Module] | None = None,
) -> Iterator[T]:
    """Yield `blocks` in order, staging non-resident blocks and prefetching the next."""
    tail_targets = normalize_module_targets(
        prefetch, label="stream_blocks(..., prefetch=...)", allow_module_list=True, first_only=True
    )
    tail_prefetch = tail_targets[0] if tail_targets else None
    if loader is None:
        yield from blocks
        return
    loader._require_open("stream_blocks")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if not loader._blocks.is_offloaded:
        yield from blocks
        return

    module_list = list(blocks)
    last = len(module_list) - 1
    loader._blocks.streamer.enter_stream_scope()
    exception_active = False
    try:
        for index, block in enumerate(module_list):
            has_internal_next = index < last
            prefetch_module: nn.Module | None = (
                module_list[index + 1] if has_internal_next else tail_prefetch
            )
            prefetch_modules = (prefetch_module,) if prefetch_module is not None else ()
            with loader._enter_module(
                block,
                prefetch_modules=prefetch_modules,
                allow_capture_prefetch=has_internal_next,
            ):
                yield block
    except BaseException:
        exception_active = True
        raise
    finally:
        loader._blocks.streamer.exit_stream_scope(exception_active=exception_active)


def stream_slices(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool = True,
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for a slice module.

    - `loader is None`, or a submodule of `loader.model` outside `offload_slices` (e.g.,
      resident or staged inside an active `offload_blocks` block): yields 1 pass over
      `module`'s live parameters/buffers with `slot_map=None` (rejecting `meta` weights
      when `ids` is on a concrete device).
    - All-VRAM `offload_slices`: yields 1 pass with `(views, ids, None, False)` containing the
      module's bound slice weights (including tied aliases; unbound buffers stay directly on
      `module`).
    - Offloaded & `ids.numel() <= max_active_slices` (decode): 1 pass via `cache_plan_fetch_` +
      `HostMailbox` + `cache_exchange_slabs_`, yielding `(views, slot_ids, None, False)`.
    - Offloaded & `ids.numel() > max_active_slices` (prefill / large batch): `cache_plan_waves_` +
      Pass 0 resident followed by transient waves (automatically double-buffered when even
      `max_active_slices >= 2`), CUDA/HIP Graph safe.
    """
    require_bool(promote, "promote")
    if loader is None:
        validate_id_tensor(ids, None, "ids")
        yield collect_module_slice_views(module, ids_device=ids.device), ids, None, False
        return
    loader._require_open("stream_slices")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    validate_id_tensor(ids, loader.device, "ids")
    raw = unwrap_module(module)
    binding = loader._slices_by_module_id.get(id(raw))
    if binding is None:
        if id(raw) not in loader._known_model_modules:
            raise ValueError(
                f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
            )
        yield collect_module_slice_views(raw, ids_device=ids.device), ids, None, False
        return
    yield from binding.loader.stream_slices(binding.span, ids, promote=promote)


def _resolve_table_target(
    loader: ModelLoader, module: nn.Module
) -> tuple[TableEntry | None, nn.Module]:
    raw = unwrap_module(module)
    if (
        loader._table_loader is not None
        and (entry := loader._table_loader.get_entry(raw)) is not None
    ):
        return entry, raw
    if id(raw) not in loader._known_model_modules:
        raise ValueError(
            f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
        )
    return None, raw


def stream_rows(
    tables: Iterable[nn.Module],
    loader: ModelLoader | None,
    ids: torch.Tensor,
) -> Iterator[torch.Tensor]:
    """Yield materialized row lookups for `tables` in order, pipelining offloaded tables.

    Works identically across GPU-resident and disk/RAM-offloaded tables, dense and quantized
    (`ConvRotInt8Tensor` / `ConvRotTrellisTensor`) tables, eager prefill, and monolithic
    CUDA/HIP Graph capture (`HostMailbox`):

    - `loader is None` or resident tables outside `offload_tables`: evaluates each module's
      weight directly on `ids`.
    - `offload_tables`: always streams from disk/RAM, overlapping the next table batch
      on the caller's single compute stream via non-blocking `HostMailbox` submit/complete
      (captured `dequantize()` inside CUDA/HIP Graphs) and yielding plain floating-point/dense
      tensors (dense yielded tensors view reusable staging buffers valid for the current
      iteration; clone if retaining across iterations).
    """
    module_list = list(tables)
    validate_table_ids(ids)
    if loader is None:
        for module in module_list:
            yield evaluate_standalone_table_module(unwrap_module(module), ids)
        return
    loader._require_open("stream_rows")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if not module_list:
        return

    resolved = [_resolve_table_target(loader, module) for module in module_list]
    if loader._table_loader is not None and any(entry is not None for entry, _ in resolved):
        targets: list[TableEntry | nn.Module] = [
            entry if entry is not None else raw for entry, raw in resolved
        ]
        yield from loader._table_loader.stream_rows(targets, ids)
        return

    for _, raw in resolved:
        yield evaluate_standalone_table_module(raw, ids)


def _resolve_single_table(
    table: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    operation: str,
) -> tuple[TableLoader, TableEntry] | nn.Module:
    validate_table_ids(ids)
    if loader is None:
        return unwrap_module(table)
    loader._require_open(operation)
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    entry, raw = _resolve_table_target(loader, table)
    if entry is None:
        return raw
    assert loader._table_loader is not None
    return loader._table_loader, entry


def lookup_rows(
    table: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Materialize a single table's rows (resident or `offload_tables`, eager or CUDA Graph)."""
    target = _resolve_single_table(table, loader, ids, "lookup_rows")
    if isinstance(target, nn.Module):
        return evaluate_standalone_table_module(target, ids)
    return target[0].lookup_rows(target[1], ids)


@contextlib.contextmanager
def prefetch_rows(
    table: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
) -> Generator[Callable[[], torch.Tensor]]:
    """Submit a single-stream non-blocking row lookup and yield a one-shot `take_rows()` callable.

    Overlaps host CPU/NVMe `RowStore` lookup behind intervening GPU compute on the caller's
    single compute stream (zero side streams, zero cross-stream events — safe inside monolithic
    CUDA/HIP Graphs on both NVIDIA and AMD RDNA4):

    - `loader is None` or resident tables outside `offload_tables`: evaluates `table` directly
      and yields a one-shot callable returning the result.
    - `offload_tables`: rings the `HostMailbox` doorbell on `__enter__` (falling back cleanly to
      single-stream blocking transfer when `ids.numel()` exceeds the mailbox capacity), completes
      into an owned tensor and releases the active-stream lock when `take_rows()` is called, and
      deterministically completes any unconsumed submission on early or exception exit.
    """
    target = _resolve_single_table(table, loader, ids, "prefetch_rows")
    if isinstance(target, nn.Module):
        ready = evaluate_standalone_table_module(target, ids)
        with yield_one_shot_rows(lambda: ready) as take:
            yield take
        return
    with target[0].prefetch_rows(target[1], ids) as take_rows:
        yield take_rows
