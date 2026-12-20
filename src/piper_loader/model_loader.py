"""Module-first `ModelLoader` coordinating blocks, slice pools, and disk-backed tables."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import torch
from torch import nn

from ._adapters import AdapterPlan, plan_adapters, release_adapter_plan
from ._blocks import BlockBuffer, BlockLoader, unwrap_module
from ._model_binding import (
    OffloadConfig,
    WeightMapping,
    bind_model,
    module_slice_views,
    normalize_module_targets,
    plan_vram_budget,
)
from ._packing import (
    require_bool,
    require_nonneg_int,
    require_pos_int,
    run_best_effort,
    validate_id_tensor,
)
from ._slices import (
    install_slice_views,
    restore_slice_meta,
    validate_resident_slices,
)
from ._tables import (
    TableEntry,
    TableStats,
    eval_standalone_table_module,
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


class ModelLoader[M: nn.Module = nn.Module]:
    """Module-first weight loader with hybrid VRAM residency, `vram_bytes`, and `unload()`.

    Walks `model.named_modules()` once at construction to bind only keys present
    in `weights` (plus `{key: None}` for adapter-materialized `meta` slots) with
    zero hidden `nn.Module` hooks or `ContextVar` state:

    - Parameters/buffers outside `offload_blocks`, `offload_slices`, and
      `offload_tables` stay resident while loaded.
    - Offloaded blocks stay resident in order up to `vram_bytes` and stream only
      the overflow through reusable per-layout ping-pong GPU buffers via
      :func:`stream_blocks` and :func:`use_block` (including CUDA/HIP Graph
      capture via `HostMailbox`).
    - Modules in `offload_slices` auto-group by layout into GPU-indexed EWMA
      slice loaders (auto-excluded from enclosing `offload_blocks`) backed by
      `HostStore` + `HostMailbox` + `SlotDirectory`, accessed via
      :func:`stream_slices`. `resident_slices` specifies slice indices kept
      permanently resident in VRAM.
    - Modules in `offload_tables` bind a unified table loader (auto-excluded
      from enclosing `offload_blocks`) participating in `vram_bytes` (keeping
      tables resident in VRAM when budget allows, spilling tables first to
      shared `S3FifoRowCache` / Direct NVMe + `HostMailbox` streaming when
      tight), accessed via :func:`stream_rows` and :func:`lookup_rows`.
    - `load(vram_bytes=None)` keeps every weight (including `offload_tables`)
      resident on `device` with zero forward offload overhead (100% CUDA/HIP
      Graph safe).
    - `unload()` frees all GPU weight buffers, releases idle table staging/VRAM,
      and restores `meta` placeholders while keeping registered records warm in
      `HostStore` RAM.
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
        table_cache_bytes: int = 0,
    ) -> None:
        self._num_block_buffers = require_pos_int(num_block_buffers, "num_block_buffers")
        config = OffloadConfig(
            offload_blocks=offload_blocks,
            offload_slices=offload_slices,
            offload_tables=offload_tables,
            max_active_slices=require_pos_int(max_active_slices, "max_active_slices"),
            resident_slices=validate_resident_slices(resident_slices),
            table_cache_bytes=require_nonneg_int(table_cache_bytes, "table_cache_bytes"),
        )
        self._model: M = model
        self.store = store
        self.device = resolve_device(device)
        if store.runtime.backend == "fake" and self.device.type == "cuda":
            raise ValueError(
                f"ModelLoader cannot target CUDA/HIP device {self.device} on a fake HostStore."
            )

        self._guard = store._new_guard(self.device)
        self._blocks = BlockLoader(
            store,
            self.device,
            num_block_buffers=self._num_block_buffers,
            guard=self._guard,
        )
        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        self._adapter_epoch_seq = 0
        self._loaded = self._closed = False

        try:
            bound = bind_model(model, weights, config, blocks=self._blocks)
        except BaseException:
            self._closed = True
            raise

        self._slice_loaders = bound.slice_loaders
        self._slices_by_mod_id = bound.slices_by_mod_id
        self._slice_param_names = bound.slice_param_names
        self._table_loader = bound.table_loader
        self._table_param_names = bound.table_param_names
        self._known_model_mods = bound.known_model_mods
        self._known_params = bound.known_params
        self._param_aliases = bound.param_aliases

    # --- Pre-load sizing and status properties ------------------------------

    @property
    def model(self) -> M:
        return self._model

    @property
    def full_vram_bytes(self) -> int:
        return (
            self._blocks.full_vram_bytes
            + sum(p.full_vram_bytes for p in self._slice_loaders)
            + (0 if self._table_loader is None else self._table_loader.full_vram_bytes)
        )

    @property
    def min_vram_bytes(self) -> int:
        return (
            self._blocks.min_vram_bytes
            + sum(p.min_vram_bytes for p in self._slice_loaders)
            + (0 if self._table_loader is None else self._table_loader.min_vram_bytes)
        )

    @property
    def vram_bytes(self) -> int:
        if not self._loaded:
            return 0
        return (
            self._blocks.current_vram_bytes
            + sum(p.vram_bytes for p in self._slice_loaders)
            + (0 if self._table_loader is None else self._table_loader.vram_bytes)
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_offloaded(self) -> bool:
        return (
            self._blocks.streamer.is_offloaded
            or any(p.is_offloaded for p in self._slice_loaders)
            or (self._table_loader is not None and self._table_loader.is_offloaded)
        )

    @property
    def num_resident_blocks(self) -> int:
        return self._blocks.num_resident_blocks

    @property
    def num_streamed_blocks(self) -> int:
        return self._blocks.streamer.num_streamed_blocks

    @property
    def adapter_epoch(self) -> int:
        return self._adapter_plan.epoch

    @property
    def bound_names(self) -> frozenset[str]:
        return frozenset(self._known_params | self._slice_param_names | self._table_param_names)

    @property
    def block_stats(self) -> BlockStats:
        return BlockStats(**self._blocks.streamer.snapshot_stats())

    @property
    def table_stats(self) -> TableStats | None:
        """Aggregate runtime statistics for `offload_tables` (or `None` if none configured)."""
        self._require_open("table_stats")
        return None if self._table_loader is None else self._table_loader.stats

    # --- Internal coordination helpers --------------------------------------

    def _require_open(self, op: str) -> None:
        if self._closed:
            raise RuntimeError(f"ModelLoader is closed; cannot call {op}().")

    def _require_idle(self, op: str) -> None:
        if self._blocks.streamer.has_active_stream():
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while a streamed block is active.")
        if any(p.has_active_stream for p in self._slice_loaders):
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while stream_slices() is active.")
        if self._table_loader is not None and self._table_loader.has_active_stream:
            raise RuntimeError(f"Cannot call ModelLoader.{op}() while stream_rows() is active.")

    def _load_slice_loaders(
        self,
        pool_plans: Sequence[tuple[int, ...] | None],
        *,
        pool_indices: Sequence[int] | None = None,
    ) -> None:
        if not self._slice_loaders:
            return
        idxs = range(len(self._slice_loaders)) if pool_indices is None else pool_indices
        loaded_pools: set[int] = set()
        for i in idxs:
            pool = self._slice_loaders[i]
            pool.load(pool_plans[i])
            loaded_pools.add(id(pool))
        install_slice_views(self._slices_by_mod_id.values(), loaded_pools)

    def _reserve_pinned_for_offloaded(self) -> None:
        """Pre-grow pinned RAM slabs for offloaded blocks/slices so `MailboxStager` workers
        can utilize the full pinned budget without invoking `host_register` during capture/replay."""
        if self.device.type == "meta":
            return
        if not (self._blocks.streamer.is_offloaded or any(p.is_offloaded for p in self._slice_loaders)):
            return
        wids = self._blocks.all_weight_ids() + self._adapter_plan.weight_ids()
        for pool in self._slice_loaders:
            wids.extend(pool.all_weight_ids())
        self.store._reserve_pinned_for(wids)

    def _quiesce_gpu(self) -> None:
        # Close MailboxStagers first (device-synchronizes & drains worker threads),
        # then sync streams and tickets before freeing streaming slots. Isolate each
        # independent sync step so one failure never skips pending-ticket draining.
        steps = [self._blocks.streamer.close_mailbox]
        if self._table_loader is not None:
            steps.extend((self._table_loader.close_mailbox, self._table_loader.clear_idle_staging))
        for pool in self._slice_loaders:
            steps.append(pool.sync_streams)
        steps.append(self._blocks.quiesce_streams)
        run_best_effort(steps)
        self._blocks.streamer.clear_streaming_slots()

    def _cool_plan_wids(
        self, plan: AdapterPlan, *, keep: AdapterPlan | None = None
    ) -> None:
        if self.device.type == "meta":
            return
        wids = plan.weight_ids()
        if keep is not None and wids:
            keep_set = set(keep.weight_ids())
            wids = [w for w in wids if w not in keep_set]
        if wids:
            self.store._cool_entries(wids)

    def _cleanup_gpu_state(self) -> None:
        steps = [
            self._quiesce_gpu,
            self._blocks.unload_units,
            lambda: self._cool_plan_wids(self._adapter_plan),
            *(p.unload for p in self._slice_loaders),
        ]
        if self._slices_by_mod_id:
            steps.append(lambda: restore_slice_meta(self._slices_by_mod_id.values()))
        if self._table_loader is not None:
            steps.append(self._table_loader.unload)
        try:
            run_best_effort(steps)
        finally:
            self._loaded = False

    def _release_current_adapter_plan(self) -> None:
        plan = self._adapter_plan
        self._adapter_plan = AdapterPlan(epoch=0, per_param={})
        release_adapter_plan(plan, self.store, guard=self._guard)

    def _prepare_target_plan(
        self,
        adapters: Sequence[Adapter] | None,
        strengths: Sequence[AdapterStrength] | None,
    ) -> tuple[AdapterPlan, bool]:
        if adapters is None:
            return self._adapter_plan, False
        unsupported: dict[str, str] = {
            **dict.fromkeys(self._table_param_names, "offload_tables"),
            **dict.fromkeys(self._slice_param_names, "offload_slices"),
        }
        plan, created = plan_adapters(
            adapters,
            strengths,
            store=self.store,
            known_params=frozenset(self._known_params),
            aliases=self._param_aliases,
            unsupported_params=unsupported or None,
            validate_value=self._blocks.validate_value_target,
            current_plan=self._adapter_plan,
            next_epoch=self._adapter_epoch_seq + 1,
        )
        if created and plan.owned_mem_wids:
            self._guard.track_wids(plan.owned_mem_wids)
        return plan, created

    # --- Public lifecycle API -----------------------------------------------

    def load(
        self,
        *,
        vram_bytes: int | None = None,
        adapters: Sequence[Adapter] | None = None,
        strengths: Sequence[AdapterStrength] | None = None,
    ) -> Self:
        """Load bound weights onto `self.device` according to `vram_bytes`."""
        self._require_open("load")
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        if adapters is None and strengths is not None:
            raise ValueError("strengths requires adapters to be provided.")
        self._require_idle("load")

        old_plan = self._adapter_plan
        k, pool_plans, t_k = plan_vram_budget(
            self._blocks,
            self._slice_loaders,
            self._table_loader,
            budget,
            num_block_buffers=self._num_block_buffers,
        )
        target_plan, new_plan_created = self._prepare_target_plan(adapters, strengths)

        try:
            if self._loaded:
                self._cleanup_gpu_state()
            self._blocks.validate_all_cpu_slots()
            self._blocks.load_units(k, plan=target_plan)
            self._load_slice_loaders(pool_plans)
            if self._table_loader is not None:
                self._table_loader.load(t_k)
        except BaseException:
            if new_plan_created:
                with contextlib.suppress(BaseException):
                    release_adapter_plan(target_plan, self.store, guard=self._guard)
            with contextlib.suppress(BaseException):
                self._cleanup_gpu_state()
            raise

        self._adapter_plan = target_plan
        self._adapter_epoch_seq = max(self._adapter_epoch_seq, target_plan.epoch)
        self._blocks.commit_layout(k, clear_dirty=True)
        self._loaded = True
        self._reserve_pinned_for_offloaded()
        if new_plan_created:
            self._cool_plan_wids(old_plan, keep=target_plan)
            release_adapter_plan(old_plan, self.store, guard=self._guard)
        return self

    def set_vram_bytes(self, vram_bytes: int | None) -> None:
        """Adjust VRAM cap at a step boundary, keeping already-resident blocks intact."""
        self._require_open("set_vram_bytes")
        budget = None if vram_bytes is None else require_nonneg_int(vram_bytes, "vram_bytes")
        self._require_idle("set_vram_bytes")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() first.")

        old_k = self._blocks.num_resident_blocks
        old_t_k = 0 if self._table_loader is None else self._table_loader.num_resident_tables
        new_k, new_pool_plans, new_t_k = plan_vram_budget(
            self._blocks,
            self._slice_loaders,
            self._table_loader,
            budget,
            num_block_buffers=self._num_block_buffers,
        )
        changed_pools = [
            i
            for i, (p, np) in enumerate(zip(self._slice_loaders, new_pool_plans, strict=True))
            if p.current_res_counts != np
        ]
        if new_k == old_k and not changed_pools and new_t_k == old_t_k:
            return

        prealloc: dict[int, BlockBuffer] = (
            self._blocks.prealloc_resident_range(old_k, new_k, plan=self._adapter_plan)
            if new_k > old_k and not changed_pools and new_t_k >= old_t_k
            else {}
        )
        try:
            self._quiesce_gpu()
            # Free shrinking resident tables & changed slices first (avoid 2x peak OOM).
            if self._table_loader is not None and new_t_k < old_t_k:
                self._table_loader.resize(old_t_k, new_t_k)
            if changed_pools:
                for i in changed_pools:
                    self._slice_loaders[i].unload()
                restore_slice_meta(
                    self._slices_by_mod_id.values(), {id(self._slice_loaders[i]) for i in changed_pools}
                )
            self._blocks.resize_units(
                old_k,
                new_k,
                plan=self._adapter_plan,
                preallocated=prealloc or None,
            )
            if changed_pools:
                self._load_slice_loaders(new_pool_plans, pool_indices=changed_pools)
            if self._table_loader is not None and new_t_k > old_t_k:
                self._table_loader.resize(old_t_k, new_t_k)
            elif self._table_loader is not None and new_t_k == old_t_k:
                self._table_loader.restore_mailbox_if_needed()
        except BaseException:
            with contextlib.suppress(BaseException):
                self._cleanup_gpu_state()
            raise

        self._blocks.commit_layout(new_k)
        self._reserve_pinned_for_offloaded()

    def set_adapters(
        self,
        adapters: Sequence[Adapter] = (),
        strengths: Sequence[AdapterStrength] | None = None,
    ) -> None:
        """Hot-swap active adapters across resident and streamed weights at a step boundary."""
        self._require_open("set_adapters")
        self._require_idle("set_adapters")
        old_plan = self._adapter_plan
        new_plan, new_plan_created = self._prepare_target_plan(adapters, strengths)
        if not new_plan_created and not self._blocks.needs_adapter_refresh:
            return
        try:
            self._blocks.apply_adapter_change(
                new_plan,
                old_plan.affected_params | new_plan.affected_params,
                loaded=self._loaded,
            )
            self._adapter_plan = new_plan
            self._adapter_epoch_seq = max(self._adapter_epoch_seq, new_plan.epoch)
            if new_plan_created:
                self._cool_plan_wids(old_plan, keep=new_plan)
                release_adapter_plan(old_plan, self.store, guard=self._guard)
                if self._loaded:
                    self._reserve_pinned_for_offloaded()
        except BaseException:
            if new_plan_created and self._adapter_plan is not new_plan:
                with contextlib.suppress(BaseException):
                    release_adapter_plan(new_plan, self.store, guard=self._guard)
            raise

    def unload(self) -> None:
        """Free all GPU weight buffers, release idle table staging/VRAM, and restore `meta`."""
        if self._closed:
            return
        self._require_idle("unload")
        if self._loaded or self._blocks.streamer.has_unquiesced_state:
            self._cleanup_gpu_state()
        elif self._table_loader is not None:
            self._table_loader.unload()

    def close(self) -> None:
        """Unload GPU buffers, close `offload_tables`, and unregister private CPU weight IDs."""
        self._require_idle("close")
        cleaned_gpu = self._loaded or self._blocks.streamer.has_unquiesced_state
        steps = [self._cleanup_gpu_state] if cleaned_gpu else []
        if not self._closed:
            table_pool = self._table_loader
            steps.extend((self._blocks.streamer.close_mailbox, *(p.close for p in self._slice_loaders)))
            if table_pool is not None:
                steps.append(lambda: table_pool.close(already_unloaded=cleaned_gpu))
            steps.extend((self._release_current_adapter_plan, self._blocks.unregister_owned_mem))
        try:
            run_best_effort(steps)
        finally:
            self._closed = True

    def __enter__(self) -> Self:
        self._require_open("__enter__")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb
        self.unload()

    @contextlib.contextmanager
    def _enter_module(
        self,
        module: nn.Module,
        *,
        prefetch_mods: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        self._require_open("use_block")
        if not self._loaded:
            raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
        with self._blocks.streamer.enter_module(
            module,
            plan=self._adapter_plan,
            prefetch_mods=prefetch_mods,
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
    prefetch_mods = normalize_module_targets(
        prefetch, label="use_block(..., prefetch=...)", allow_module_list=False
    )
    if loader is None:
        yield
        return
    with loader._enter_module(module, prefetch_mods=prefetch_mods):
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
    if not loader._blocks.streamer.is_offloaded:
        yield from blocks
        return

    mod_list = list(blocks)
    last = len(mod_list) - 1
    loader._blocks.streamer.enter_stream_scope()
    exc_active = False
    try:
        for i, blk in enumerate(mod_list):
            has_internal_next = i < last
            prefetch_mod: nn.Module | None = mod_list[i + 1] if has_internal_next else tail_prefetch
            prefetch_mods = (prefetch_mod,) if prefetch_mod is not None else ()
            with loader._enter_module(
                blk,
                prefetch_mods=prefetch_mods,
                allow_capture_prefetch=has_internal_next,
            ):
                yield blk
    except BaseException:
        exc_active = True
        raise
    finally:
        loader._blocks.streamer.exit_stream_scope(exc_active=exc_active)


def stream_slices(
    module: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
    *,
    promote: bool = True,
) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
    """Yield `(views, ids, slot_map, accumulate)` passes for an `offload_slices` module.

    - `loader is None`: yields 1 pass over `module`'s live parameters/buffers with `slot_map=None`.
    - All-VRAM resident: yields 1 pass with `(views, ids, None, False)` containing the module's
      bound slice weights (including tied aliases; unbound buffers stay directly on `module`).
    - Offloaded & `ids.numel() <= max_active_slices` (decode): 1 pass via `cache_plan_fetch_` +
      `HostMailbox` + `cache_exchange_slabs_`, yielding `(views, slot_ids, None, False)`.
    - Offloaded & `ids.numel() > max_active_slices` (prefill / large batch): `cache_plan_waves_` +
      Pass 0 resident followed by transient waves (automatically double-buffered when even
      `max_active_slices >= 2`), CUDA/HIP Graph safe.
    """
    require_bool(promote, "promote")
    if loader is None:
        validate_id_tensor(ids, None, "ids")
        yield module_slice_views(module), ids, None, False
        return
    loader._require_open("stream_slices")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    validate_id_tensor(ids, loader.device, "ids")
    raw = unwrap_module(module)
    binding = loader._slices_by_mod_id.get(id(raw))
    if binding is None:
        raise ValueError(f"Module {type(raw).__name__} is not registered in offload_slices.")
    yield from binding.pool.stream_slices(binding.span, ids, promote=promote)


def _resolve_table_target(
    loader: ModelLoader, module: nn.Module
) -> tuple[TableEntry | None, nn.Module]:
    raw = unwrap_module(module)
    if loader._table_loader is not None and (entry := loader._table_loader.get_entry(raw)) is not None:
        return entry, raw
    if id(raw) not in loader._known_model_mods:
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
    - `offload_tables` kept resident by `vram_bytes`: evaluates the GPU-resident table
      directly with zero disk I/O or Host Nodes.
    - `offload_tables` spilled to disk/RAM: prefetches the next table asynchronously on a
      side stream into 2 shared ping-pong GPU buffers (1-DMA H2D per batch size, captured
      `dequantize()` inside CUDA/HIP Graphs) and yields plain floating-point/dense tensors.
    """
    mod_list = list(tables)
    validate_table_ids(ids)
    if loader is None:
        for mod in mod_list:
            yield eval_standalone_table_module(unwrap_module(mod), ids)
        return
    loader._require_open("stream_rows")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    if not mod_list:
        return

    resolved = [_resolve_table_target(loader, mod) for mod in mod_list]
    if loader._table_loader is not None and any(entry is not None for entry, _ in resolved):
        items: list[TableEntry | nn.Module] = [
            entry if entry is not None else raw for entry, raw in resolved
        ]
        yield from loader._table_loader.stream_rows(items, ids)
        return

    for _, raw in resolved:
        yield eval_standalone_table_module(raw, ids)


def lookup_rows(
    table: nn.Module,
    loader: ModelLoader | None,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Materialize a single table's rows (resident or `offload_tables`, eager or CUDA Graph)."""
    validate_table_ids(ids)
    if loader is None:
        return eval_standalone_table_module(unwrap_module(table), ids)
    loader._require_open("lookup_rows")
    if not loader.is_loaded:
        raise RuntimeError("ModelLoader is not loaded; call load() before running forward.")
    entry, raw = _resolve_table_target(loader, table)
    if entry is None:
        return eval_standalone_table_module(raw, ids)
    assert loader._table_loader is not None
    return loader._table_loader.lookup_rows(entry, ids)
