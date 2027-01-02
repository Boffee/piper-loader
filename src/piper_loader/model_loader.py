"""Module-first `ModelLoader` coordinating blocks, slice loaders, and disk-backed tables."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import torch
from torch import nn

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
from ._slice_layout import validate_resident_slices
from ._slices import SliceBinding, SliceLoader
from ._staging import is_current_stream_capturing
from ._tables import (
    TableLoader,
    TableSpec,
    TableStats,
    evaluate_standalone_table_module,
    validate_table_ids,
)
from .adapters import Adapter, AdapterPlan, AdapterStrength, plan_adapters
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


type _Engine = BlockLoader | SliceLoader | TableLoader


@dataclass(frozen=True)
class _LoadState:
    max_vram_bytes: int | None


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
      closes `offload_tables` and unregisters private CPU entries.
    - Concurrency: one `ModelLoader` instance is owned by a single Python thread per GPU replica;
      create one `ModelLoader` per GPU replica sharing one thread-safe :class:`HostStore`.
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
            max_table_cache_bytes=require_nonnegative_int(max_table_cache_bytes, "max_table_cache_bytes"),
        )
        self._model: M = model
        self.store = store
        self.device = resolve_device(device)
        if store.runtime.backend == "fake" and self.device.type == "cuda":
            raise ValueError(f"ModelLoader cannot target CUDA/HIP device {self.device} on a fake HostStore.")

        self._guard = store._create_guard(self.device)
        self._adapter_plan = AdapterPlan(version=0, per_parameter={})
        self._adapter_version_sequence = 0
        self._load_state: _LoadState | None = None
        self._closed = False
        try:
            self._bound = bind_model(
                model, weights, config, store=store, device=self.device,
                num_block_buffers=self._num_block_buffers, guard=self._guard,
            )
        except BaseException:
            self._closed = True
            raise

        self._engines: tuple[_Engine, ...] = (
            self._bound.blocks,
            *self._bound.slice_loaders,
            *((self._bound.table_loader,) if self._bound.table_loader is not None else ()),
        )

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def model(self) -> M:
        return self._model

    @property
    def full_vram_bytes(self) -> int:
        return sum(engine.full_vram_bytes for engine in self._engines)

    @property
    def min_vram_bytes(self) -> int:
        return sum(engine.min_vram_bytes for engine in self._engines)

    @property
    def vram_bytes(self) -> int:
        return sum(engine.vram_bytes for engine in self._engines)

    @property
    def is_loaded(self) -> bool:
        return self._load_state is not None

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        return any(engine.is_offloaded for engine in self._engines)

    @property
    def num_resident_blocks(self) -> int:
        return self._bound.blocks.num_resident_blocks

    @property
    def num_streamed_blocks(self) -> int:
        return self._bound.blocks.num_streamed_blocks

    @property
    def adapter_version(self) -> int:
        return self._adapter_plan.version

    @property
    def parameter_names(self) -> frozenset[str]:
        return (
            self._bound.known_parameters
            | self._bound.slice_parameter_names
            | self._bound.table_parameter_names
        )

    @property
    def block_stats(self) -> BlockStats:
        self._require_open("block_stats")
        return BlockStats(**self._bound.blocks.snapshot_stats())

    @property
    def table_stats(self) -> TableStats | None:
        """Aggregate runtime statistics for `offload_tables` (or `None` if none configured)."""
        self._require_open("table_stats")
        return None if self._bound.table_loader is None else self._bound.table_loader.stats

    # --- Internal coordination helpers --------------------------------------

    def _require_open(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"ModelLoader is closed; cannot call {operation}().")

    def _require_loaded(self, operation: str) -> None:
        self._require_open(operation)
        if self._load_state is None:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")

    def _require_known_module(self, module: nn.Module) -> None:
        if id(module) not in self._bound.known_model_modules:
            raise ValueError(f"Module {type(module).__name__} does not belong to this ModelLoader's model.")

    def _require_idle(self, operation: str) -> None:
        for engine in self._engines:
            if engine.has_active_stream:
                raise RuntimeError(
                    f"Cannot call ModelLoader.{operation}() while {engine.active_stream_label} is active."
                )

    def _require_not_capturing(self, operation: str) -> None:
        if is_current_stream_capturing(self.store.runtime, self.device):
            raise RuntimeError(f"Cannot call ModelLoader.{operation}() during CUDA/HIP Graph capture.")

    def _reserve_pinned_for_offloaded(self) -> None:
        if self.device.type == "meta":
            return
        block_groups = self._bound.blocks.collect_offloaded_entry_groups()
        slice_groups = [g for loader in self._bound.slice_loaders for g in loader.collect_offloaded_entry_groups()]
        tier_groups = [*block_groups, *slice_groups]
        self._guard.set_tier_groups(tier_groups, len(block_groups))
        if entry_ids := [eid for group in tier_groups for eid in group]:
            self.store._reserve_pinned_for(entry_ids)

    def _drain_gpu(self) -> None:
        # Drain every engine independently so one sync failure never skips pending cleanup.
        run_best_effort(engine.drain for engine in self._engines)

    def _cool_plan_entries(self, plan: AdapterPlan, *, keep: AdapterPlan | None = None) -> None:
        if self.device.type == "meta":
            return
        entry_ids = plan.collect_entry_ids()
        if keep is not None and entry_ids:
            keep_set = set(keep.collect_entry_ids())
            entry_ids = [eid for eid in entry_ids if eid not in keep_set]
        if entry_ids:
            self.store._cool_entries(entry_ids)

    def _release_gpu_state(self) -> None:
        steps: list[Callable[[], object]] = [
            self._guard.clear_tier_groups,
            *(engine.unload for engine in self._engines),
        ]
        if self._load_state is not None:
            steps.insert(0, lambda: self._cool_plan_entries(self._adapter_plan))
        try:
            run_best_effort(steps)
        finally:
            self._load_state = None

    # --- Public lifecycle API -----------------------------------------------

    def _resize_loaded(
        self, new_num_resident_blocks: int, new_slice_plans: Sequence[tuple[int, ...] | None]
    ) -> None:
        old_num_resident_blocks = self._bound.blocks.num_resident_blocks
        changed_loaders = [
            i
            for i, (loader, plan) in enumerate(zip(self._bound.slice_loaders, new_slice_plans, strict=True))
            if loader.current_tier_num_resident != plan
        ]
        if new_num_resident_blocks == old_num_resident_blocks and not changed_loaders:
            return
        try:
            self._drain_gpu()
            # Free changed slices first to avoid 2x peak OOM.
            for i in changed_loaders:
                self._bound.slice_loaders[i].unload()
            if new_num_resident_blocks != old_num_resident_blocks:
                self._bound.blocks.resize(new_num_resident_blocks, plan=self._adapter_plan)
            for i in changed_loaders:
                self._bound.slice_loaders[i].load(new_slice_plans[i])
        except BaseException:
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise
        self._reserve_pinned_for_offloaded()

    def load(self, *, max_vram_bytes: int | None = None) -> Self:
        """Load bound weights onto `self.device` (or live-resize VRAM in place if already loaded)."""
        self._require_open("load")
        budget = None if max_vram_bytes is None else require_nonnegative_int(max_vram_bytes, "max_vram_bytes")
        self._require_idle("load")
        self._require_not_capturing("load")

        num_resident_blocks, slice_plans = plan_vram_budget(
            self._bound.blocks,
            self._bound.slice_loaders,
            self._bound.table_loader,
            budget,
            num_block_buffers=self._num_block_buffers,
        )
        if self._load_state is not None and not self._bound.blocks.needs_adapter_refresh:
            self._resize_loaded(num_resident_blocks, slice_plans)
            self._load_state = _LoadState(budget)
            return self

        try:
            if self._load_state is not None:
                self._release_gpu_state()
            self._bound.blocks.validate_all_cpu_fields()
            self._bound.blocks.load(num_resident_blocks, plan=self._adapter_plan)
            for loader, plan in zip(self._bound.slice_loaders, slice_plans, strict=True):
                loader.load(plan)
            if self._bound.table_loader is not None:
                self._bound.table_loader.load()
        except BaseException:
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise

        self._load_state = _LoadState(budget)
        self._reserve_pinned_for_offloaded()
        return self

    def rebalance(self) -> bool:
        """Rebalance mixed-bitrate `offload_slices` VRAM tiers between turns using EWMA heat.

        Strictly between-turn / idle (never called during forward or CUDA/HIP Graph capture).
        Returns `False` with zero reallocation when already balanced; returns `True` when any
        slice pool repacked its VRAM slabs (callers must re-capture CUDA/HIP Graphs).
        """
        self._require_open("rebalance")
        self._require_idle("rebalance")
        self._require_not_capturing("rebalance")
        if self._load_state is None or self._load_state.max_vram_bytes is None:
            return False
        if not any(loader.can_rebalance for loader in self._bound.slice_loaders):
            return False

        self._drain_gpu()
        plans = plan_rebalance_loaders(
            self._bound.blocks,
            self._bound.slice_loaders,
            self._bound.table_loader,
            self._load_state.max_vram_bytes,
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
                loader.load(new_resident, resident_slices=resident_slices, previous_directory=old_directory)
                del old_directory
        except BaseException:
            released.clear()
            with contextlib.suppress(BaseException):
                self._release_gpu_state()
            raise

        self._reserve_pinned_for_offloaded()
        return True

    def set_adapters(
        self, adapters: Sequence[Adapter] = (), strengths: Sequence[AdapterStrength] | None = None
    ) -> None:
        """Configure or hot-swap active adapters across resident and streamed weights."""
        self._require_open("set_adapters")
        self._require_idle("set_adapters")
        self._require_not_capturing("set_adapters")
        old_plan = self._adapter_plan
        unsupported: dict[str, str] = {
            **dict.fromkeys(self._bound.table_parameter_names, "offload_tables"),
            **dict.fromkeys(self._bound.slice_parameter_names, "offload_slices"),
        }
        new_plan, new_plan_created = plan_adapters(
            adapters,
            strengths,
            store=self.store,
            known_parameters=self._bound.known_parameters,
            aliases=self._bound.parameter_aliases,
            unsupported_parameters=unsupported or None,
            validate_value=self._bound.blocks.validate_value_target,
            current_plan=old_plan,
            next_version=self._adapter_version_sequence + 1,
        )
        if new_plan_created and new_plan.owned_memory_entry_ids:
            self._guard.track_entries(new_plan.owned_memory_entry_ids)
        if not new_plan_created and not self._bound.blocks.needs_adapter_refresh:
            return
        try:
            self._bound.blocks.apply_adapter_change(
                new_plan,
                old_plan.affected_parameters | new_plan.affected_parameters,
                loaded=self._load_state is not None,
            )
            self._adapter_plan = new_plan
            self._adapter_version_sequence = max(self._adapter_version_sequence, new_plan.version)
            if new_plan_created:
                self._cool_plan_entries(old_plan, keep=new_plan)
                self._guard.unregister_entries(old_plan.owned_memory_entry_ids)
                if self._load_state is not None:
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
        self._require_not_capturing("unload")
        self._release_gpu_state()

    def close(self) -> None:
        """Unload GPU buffers, close `offload_tables`, and unregister private CPU entry IDs."""
        if self._closed:
            return
        self._require_idle("close")
        self._require_not_capturing("close")

        def _reset_adapters() -> None:
            self._adapter_plan = AdapterPlan(version=0, per_parameter={})

        steps: list[Callable[[], object]] = [
            self._release_gpu_state,
            *(engine.close for engine in self._engines),
            _reset_adapters,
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
        self._require_loaded("use_block")
        pool = self._bound.blocks.stream_pool
        if pool is None:
            yield
            return
        with pool.enter_module(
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
    loader._require_loaded("stream_blocks")
    pool = loader._bound.blocks.stream_pool
    if pool is None:
        yield from blocks
        return

    module_list = list(blocks)
    last = len(module_list) - 1
    pool.enter_stream_scope()
    exception_active = completed = False
    try:
        if module_list:
            resolved = pool.resolve_blocks(module_list)
            tail_block = None if tail_prefetch is None else pool.resolve_block(tail_prefetch)
            future_streamed = tuple(b for b in (*resolved, tail_block) if b is not None)
            future_cursor = 0
            for index, (module, block) in enumerate(zip(module_list, resolved, strict=True)):
                loader._require_loaded("stream_blocks")
                if block is not None:
                    future_cursor += 1
                has_internal_next = index < last
                next_block = resolved[index + 1] if has_internal_next else tail_block
                prefetch_blocks = (
                    (next_block,)
                    if next_block is not None and (block is None or next_block.block_id != block.block_id)
                    else ()
                )
                with pool.enter_block(
                    block,
                    plan=loader._adapter_plan,
                    prefetch_blocks=prefetch_blocks,
                    host_prefetch_blocks=future_streamed,
                    host_prefetch_start=future_cursor,
                    allow_capture_prefetch=has_internal_next,
                ):
                    yield module
        completed = True
    except BaseException as exc:
        exception_active = not isinstance(exc, GeneratorExit)
        raise
    finally:
        if not completed:
            loader._guard.clear_prefetch()
        pool.exit_stream_scope(exception_active=exception_active)


def _resolve_slice_target(
    module: nn.Module, loader: ModelLoader | None, ids: torch.Tensor, *, promote: bool, operation: str
) -> tuple[SliceBinding, None] | tuple[None, Mapping[str, torch.Tensor]]:
    require_bool(promote, "promote")
    if loader is None:
        validate_id_tensor(ids, None, "ids")
        slice_modules: frozenset[int] = frozenset()
    else:
        loader._require_loaded(operation)
        validate_id_tensor(ids, loader.device, "ids")
        raw = unwrap_module(module)
        if (binding := loader._bound.slices_by_module_id.get(id(raw))) is not None:
            return binding, None
        loader._require_known_module(raw)
        slice_modules = loader._bound.slice_modules
    return None, collect_module_slice_views(module, ids_device=ids.device, slice_modules=slice_modules)


def stream_slices(
    module: nn.Module, loader: ModelLoader | None, ids: torch.Tensor, *, promote: bool = True
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for a slice module."""
    binding, views = _resolve_slice_target(module, loader, ids, promote=promote, operation="stream_slices")
    if binding is None:
        assert views is not None
        yield views, ids, None, False
        return
    yield from binding.loader.stream_slices(binding.span, ids, promote=promote)


@contextlib.contextmanager
def prefetch_slices(
    module: nn.Module, loader: ModelLoader | None, ids: torch.Tensor, *, promote: bool = True
) -> Generator[
    Callable[[], Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]]
]:
    """Start an offloaded slice fetch early and yield a one-shot `take_slices()` callable."""
    binding, views = _resolve_slice_target(module, loader, ids, promote=promote, operation="prefetch_slices")
    if binding is None:
        assert views is not None
        with enter_prefetch_scope(
            lambda: iter(((views, ids, None, False),)), label="prefetch_slices()", take_label="take_slices()"
        ) as take:
            yield take
        return
    with binding.loader.prefetch_slices(binding.span, ids, promote=promote) as take:
        yield take


def _resolve_table_targets(
    tables: Sequence[nn.Module], loader: ModelLoader | None, ids: torch.Tensor, operation: str
) -> tuple[TableLoader | None, list[TableSpec | nn.Module]]:
    validate_table_ids(ids)
    if loader is None:
        return None, [unwrap_module(module) for module in tables]
    loader._require_loaded(operation)
    table_loader = loader._bound.table_loader
    targets: list[TableSpec | nn.Module] = []
    has_offloaded = False
    for module in tables:
        raw = unwrap_module(module)
        if table_loader is not None and (spec := table_loader.get_spec(raw)) is not None:
            targets.append(spec)
            has_offloaded = True
        else:
            loader._require_known_module(raw)
            targets.append(raw)
    return (table_loader if has_offloaded else None), targets


def stream_rows(
    tables: Iterable[nn.Module], loader: ModelLoader | None, ids: torch.Tensor
) -> Iterator[torch.Tensor]:
    """Yield materialized row lookups for `tables` in order, pipelining offloaded tables."""
    table_loader, targets = _resolve_table_targets(list(tables), loader, ids, "stream_rows")
    if table_loader is not None:
        yield from table_loader.stream_rows(targets, ids)
        return
    for target in targets:
        assert isinstance(target, nn.Module)
        yield evaluate_standalone_table_module(target, ids)


def lookup_rows(table: nn.Module, loader: ModelLoader | None, ids: torch.Tensor) -> torch.Tensor:
    """Materialize a single table's rows (resident or `offload_tables`, eager or CUDA Graph)."""
    table_loader, targets = _resolve_table_targets((table,), loader, ids, "lookup_rows")
    target = targets[0]
    if table_loader is None or isinstance(target, nn.Module):
        assert isinstance(target, nn.Module)
        return evaluate_standalone_table_module(target, ids)
    return table_loader.lookup_rows(target, ids)


@contextlib.contextmanager
def prefetch_rows(
    table: nn.Module, loader: ModelLoader | None, ids: torch.Tensor
) -> Generator[Callable[[], torch.Tensor]]:
    """Submit a single-stream non-blocking row lookup and yield a one-shot `take_rows()` callable."""
    table_loader, targets = _resolve_table_targets((table,), loader, ids, "prefetch_rows")
    target = targets[0]
    if table_loader is None or isinstance(target, nn.Module):
        assert isinstance(target, nn.Module)
        ready = evaluate_standalone_table_module(target, ids)
        with enter_prefetch_scope(lambda: ready, label="prefetch_rows()", take_label="take_rows()") as take:
            yield take
        return
    with table_loader.prefetch_rows(target, ids) as take_rows:
        yield take_rows
