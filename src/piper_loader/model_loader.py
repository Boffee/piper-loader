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
    plan_rebalance_loaders,
    plan_vram_budget,
)
from ._packing import (
    enter_prefetch_scope,
    require_bool,
    require_nonnegative_int,
    require_positive_int,
    run_best_effort,
    validate_id_tensor,
)
from ._slices import SliceBinding, validate_resident_slices
from ._tables import (
    TableEntry,
    TableLoader,
    TableStats,
    evaluate_standalone_table_module,
    validate_table_ids,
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
    "prefetch_slices",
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

    Walks `model.named_modules()` once at construction to bind keys in `weights` (plus `{key: None}`
    adapter placeholders) with zero hidden `nn.Module` hooks or `ContextVar` state:

    - Unpartitioned parameters/buffers stay resident while loaded.
    - `offload_blocks`: stays resident in order up to `max_vram_bytes`, streaming overflow via
      :func:`stream_blocks` and :func:`use_block` (CUDA/HIP Graph safe via `HostMailbox`).
    - `offload_slices`: auto-grouped GPU-indexed EWMA slice loaders (`HostStore` + `HostMailbox` +
      `SlotDirectory`, auto-excluded from enclosing `offload_blocks`), accessed via
      :func:`stream_slices` and :func:`prefetch_slices` (`resident_slices` stays VRAM-resident).
    - `offload_tables`: unified always-offloaded row-table loader (`S3FifoRowCache` / Direct NVMe
      + single-stream `HostMailbox`, auto-excluded from `offload_blocks`), accessed via
      :func:`stream_rows`, :func:`lookup_rows`, and :func:`prefetch_rows`.
    - `load(max_vram_bytes=None)` keeps non-table weights resident while keeping `offload_tables`
      offloaded; `unload()` frees GPU state and restores `meta`; `close()` / `with` exit also
      closes `offload_tables` and unregisters private CPU entries. Create one `ModelLoader` per
      GPU replica sharing one :class:`HostStore`.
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
        self._slice_modules = bound.slice_modules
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

    def _require_loaded(self, operation: str) -> None:
        self._require_open(operation)
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")

    def _require_known_module(self, module: nn.Module) -> None:
        if id(module) not in self._known_model_modules:
            raise ValueError(
                f"Module {type(module).__name__} does not belong to this ModelLoader's model."
            )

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
        """Update Step-1 strided host tier groups and pre-grow pinned chunks for offloaded weights."""
        if self.device.type == "meta":
            return
        block_groups, prefetch_bytes = self._blocks.collect_offloaded_entry_groups(
            self._adapter_plan
        )
        slice_groups = [
            g for loader in self._slice_loaders for g in loader.collect_offloaded_entry_groups()
        ]
        tier_groups = [*block_groups, *slice_groups]
        self._guard.set_tier_groups(tier_groups, prefetch_bytes, len(block_groups))
        entry_ids = [entry_id for group in tier_groups for entry_id in group]
        if entry_ids:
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
        steps: list[Callable[[], object]] = [
            self._guard.clear_tier_groups,
            *(sub.unload for sub in self._sub_loaders),
        ]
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
        plans = plan_rebalance_loaders(
            self._blocks, self._slice_loaders, self._table_loader, self._max_vram_bytes
        )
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
        host_prefetch_modules: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        self._require_loaded("use_block")
        with self._blocks.streamer.enter_module(
            module, plan=self._adapter_plan, prefetch_modules=prefetch_modules,
            host_prefetch_modules=host_prefetch_modules,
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
    loader._require_loaded("stream_blocks")
    if not loader._blocks.is_offloaded:
        yield from blocks
        return

    module_list = list(blocks)
    last = len(module_list) - 1
    tail_tuple = (tail_prefetch,) if tail_prefetch is not None else ()
    loader._blocks.streamer.enter_stream_scope()
    exception_active = completed = False
    try:
        for index, block in enumerate(module_list):
            has_internal_next = index < last
            next_mod = module_list[index + 1] if has_internal_next else tail_prefetch
            with loader._enter_module(
                block,
                prefetch_modules=(next_mod,) if next_mod is not None else (),
                host_prefetch_modules=(*module_list[index + 1 :], *tail_tuple),
                allow_capture_prefetch=has_internal_next,
            ):
                yield block
        completed = True
    except BaseException:
        exception_active = True
        raise
    finally:
        if not completed:
            loader._guard.clear_prefetch()
        loader._blocks.streamer.exit_stream_scope(exception_active=exception_active)


def _resolve_slice_target(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool,
    operation: str,
) -> tuple[SliceBinding, None] | tuple[None, Mapping[str, torch.Tensor]]:
    require_bool(promote, "promote")
    if loader is None:
        validate_id_tensor(ids, None, "ids")
        slice_modules: frozenset[int] = frozenset()
    else:
        loader._require_loaded(operation)
        validate_id_tensor(ids, loader.device, "ids")
        raw = unwrap_module(module)
        if (binding := loader._slices_by_module_id.get(id(raw))) is not None:
            return binding, None
        loader._require_known_module(raw)
        slice_modules = loader._slice_modules
    return None, collect_module_slice_views(module, ids_device=ids.device, slice_modules=slice_modules)


def stream_slices(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool = True,
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for a slice module.

    - `loader is None`, resident/block-staged own submodules disjoint from `offload_slices`, or
      all-VRAM `offload_slices`: yields 1 pass `(views, ids, None, False)` (rejecting `meta`
      weights with concrete `ids`).
    - Offloaded & `ids.numel() <= max_active_slices` (decode): 1 pass via `cache_plan_fetch_` +
      `HostMailbox` + `cache_exchange_slabs_`, yielding `(views, slot_ids, None, False)`.
    - Offloaded & `ids.numel() > max_active_slices` (prefill): `cache_plan_waves_` + resident
      Pass 0 followed by transient waves (double-buffered when even `max_active_slices >= 2`).
    """
    binding, views = _resolve_slice_target(
        module, loader, ids, promote=promote, operation="stream_slices"
    )
    if binding is None:
        assert views is not None
        yield views, ids, None, False
        return
    yield from binding.loader.stream_slices(binding.span, ids, promote=promote)


@contextlib.contextmanager
def prefetch_slices(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool = True,
) -> Generator[
    Callable[[], Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]]
]:
    """Start an offloaded slice fetch early and yield a one-shot `take_slices()` callable.

    Overlaps offloaded decode (`ids.numel() <= max_active_slices`) and Wave 0 of offloaded wave
    passes (`ids.numel() > max_active_slices`) behind intervening GPU compute (CUDA: background
    copy stream overlapping host prep and PCIe H2D; ROCm/HIP & `meta`: single-stream non-blocking
    `HostMailbox` submit/complete), stays CUDA/HIP Graph safe with zero extra VRAM, and
    deterministically completes any unconsumed submission on early or exception exit.
    """
    binding, views = _resolve_slice_target(
        module, loader, ids, promote=promote, operation="prefetch_slices"
    )
    if binding is None:
        assert views is not None
        with enter_prefetch_scope(
            lambda: iter(((views, ids, None, False),)),
            label="prefetch_slices()",
            take_label="take_slices()",
        ) as take:
            yield take
        return
    with binding.loader.prefetch_slices(binding.span, ids, promote=promote) as take:
        yield take


def _resolve_table_target(
    loader: ModelLoader, module: nn.Module
) -> tuple[TableEntry | None, nn.Module]:
    raw = unwrap_module(module)
    if (
        loader._table_loader is not None
        and (entry := loader._table_loader.get_entry(raw)) is not None
    ):
        return entry, raw
    loader._require_known_module(raw)
    return None, raw


def stream_rows(
    tables: Iterable[nn.Module],
    loader: ModelLoader | None,
    ids: torch.Tensor,
) -> Iterator[torch.Tensor]:
    """Yield materialized row lookups for `tables` in order, pipelining offloaded tables.

    - `loader is None` or resident tables outside `offload_tables`: evaluates each module directly.
    - `offload_tables`: streams from disk/RAM on the caller's single compute stream via
      non-blocking `HostMailbox` submit/complete (CUDA/HIP Graph safe, dense or quantized). Dense
      yielded tensors view reusable staging buffers valid for the current iteration.
    """
    module_list = list(tables)
    validate_table_ids(ids)
    if loader is None:
        for module in module_list:
            yield evaluate_standalone_table_module(unwrap_module(module), ids)
        return
    loader._require_loaded("stream_rows")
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
    loader._require_loaded(operation)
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

    Overlaps host CPU/NVMe `RowStore` lookup behind intervening GPU compute on the caller's single
    compute stream (CUDA/HIP Graph safe on NVIDIA and AMD RDNA4; falls back cleanly to blocking
    transfer above mailbox capacity or direct evaluation when resident), returning an owned tensor
    on `take_rows()` and deterministically completing any unconsumed submission on exit.
    """
    target = _resolve_single_table(table, loader, ids, "prefetch_rows")
    if isinstance(target, nn.Module):
        ready = evaluate_standalone_table_module(target, ids)
        with enter_prefetch_scope(
            lambda: ready, label="prefetch_rows()", take_label="take_rows()"
        ) as take:
            yield take
        return
    with target[0].prefetch_rows(target[1], ids) as take_rows:
        yield take_rows
