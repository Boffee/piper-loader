"""Internal whole-block streaming slot pool, prefetch scheduler, and graph-capture engine."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Generator, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ._adapters import AdapterPlan, apply_param_plan
from ._packing import ParamTarget, align_up, set_targets
from ._quantized import (
    RegisteredQuantized,
    allocate_quantized_buffers,
    transcode_staged_on_stream,
)
from ._staging import (
    EntryGuard,
    MailboxHandle,
    StageBatchFn,
    StreamPair,
    device_ctx,
    transfer_tensors,
    uses_mailbox,
)
from .host_store import HostStore

_BLOCK_MAILBOX_CHUNK_BYTES = 1024 * 1024
_BLOCK_MAILBOX_MAX_ITEMS = 16


@dataclass
class BoundWeight:
    full_name: str
    rel_name: str
    targets: tuple[ParamTarget, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    placeholder_shape: tuple[int, ...]
    placeholder_dtype: torch.dtype
    gpu_bytes: int
    weight_ids: tuple[int, ...]
    owned_mem_wids: tuple[int, ...] = ()
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass
class BlockUnit:
    unit_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[BoundWeight, ...]
    flat_weight_ids: tuple[int, ...]
    gpu_bytes: int


@dataclass
class BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]]
    raw_ptrs: tuple[int, ...]
    base_active_tensors: list[torch.Tensor | None]
    active_tensors: list[torch.Tensor]
    resident: tuple[int, int] | None = None
    in_use: bool = False
    last_use: int = 0
    has_reader: bool = False
    ready_event: torch.cuda.Event | None = None
    reader_event: torch.cuda.Event | None = None


def unwrap_module(mod: nn.Module) -> nn.Module:
    cur = mod
    while isinstance(orig := getattr(cur, "_orig_mod", None), nn.Module):
        cur = orig
    return cur


def placeholder_meta(w: BoundWeight) -> torch.Tensor:
    return torch.empty(w.placeholder_shape, dtype=w.placeholder_dtype, device="meta")


def restore_unit_meta(unit: BlockUnit) -> None:
    with torch.inference_mode(False):
        for w in unit.weights:
            set_targets(w.targets, placeholder_meta(w))


def alloc_base_weight(
    w: BoundWeight, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    if w.quantized is not None:
        raw_map, active = allocate_quantized_buffers(w.quantized, device)
        raws = tuple(raw_map[name] for name in w.quantized.slot_names)
        return raws, active
    if w.is_meta:
        return (), torch.empty(w.shape, dtype=w.dtype, device="meta")
    buf = torch.empty(w.shape, dtype=w.dtype, device=device)
    return (buf,), buf


def _allocate_stream_slot(unit: BlockUnit, device: torch.device) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_ptrs: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for w in unit.weights:
            raws, active = alloc_base_weight(w, device)
            raw_by_weight.append(raws)
            raw_ptrs.extend(int(t.data_ptr()) for t in raws)
            base_active_tensors.append(active)
            active_tensors.append(active)
    ready_ev: torch.cuda.Event | None = None
    reader_ev: torch.cuda.Event | None = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            ready_ev = torch.cuda.Event(enable_timing=False)
            reader_ev = torch.cuda.Event(enable_timing=False)
    return BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_ptrs=tuple(raw_ptrs),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
        ready_event=ready_ev,
        reader_event=reader_ev,
    )


def _pick_idle_slot(
    pool: Sequence[BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> BlockBuffer | None:
    best_lru: BlockBuffer | None = None
    for s in pool:
        if s.in_use or id(s) in exclude:
            continue
        if s.resident is None:
            return s
        if best_lru is None or s.last_use < best_lru.last_use:
            best_lru = s
    return best_lru


def install_slot(unit: BlockUnit, slot: BlockBuffer) -> None:
    for w, tensor in zip(unit.weights, slot.active_tensors, strict=True):
        set_targets(w.targets, tensor)


def record_ticket(
    guard: EntryGuard,
    stream: int,
    ticket: int,
    keep_alive: Sequence[object] | None = None,
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)


class BlockStreamPool:
    """Ping-pong GPU streaming slot pool, prefetch scheduler, and capture mailbox for `BlockLoader`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        streams: StreamPair,
        guard: EntryGuard,
        *,
        num_block_buffers: int,
    ) -> None:
        self.store = store
        self.device = device
        self._streams = streams
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._mb: MailboxHandle | None = None
        self._mb_chunk_bytes = _BLOCK_MAILBOX_CHUNK_BYTES

        self._known_model_mods: frozenset[int] = frozenset()
        self._slots_by_layout: dict[tuple[object, ...], list[BlockBuffer]] = {}
        self._streamed_by_mod_id: dict[int, BlockUnit] = {}

        self._graph_captured = self._was_capturing = False
        self._slot_lock = threading.Lock()
        self._stream_scope_depth = self._stream_seq = 0
        self._stats: dict[str, int] = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

    def set_known_model_mods(self, known_model_mods: frozenset[int]) -> None:
        self._known_model_mods = known_model_mods

    @property
    def is_offloaded(self) -> bool:
        return bool(self._streamed_by_mod_id)

    @property
    def num_streamed_blocks(self) -> int:
        return len(self._streamed_by_mod_id)

    @property
    def uses_mailbox(self) -> bool:
        return uses_mailbox(self.store, self.device)

    @property
    def has_open_mailbox(self) -> bool:
        return self._mb is not None and self._mb.is_open

    @property
    def has_gpu_state(self) -> bool:
        with self._slot_lock:
            return (
                bool(self._slots_by_layout)
                or bool(self._streamed_by_mod_id)
                or (self._mb is not None and self._mb.is_open)
            )

    def has_active_stream(self) -> bool:
        with self._slot_lock:
            return any(s.in_use for pool in self._slots_by_layout.values() for s in pool)

    def snapshot_stats(self) -> dict[str, int]:
        with self._slot_lock:
            return dict(self._stats)

    def streamed_units(self) -> tuple[BlockUnit, ...]:
        return tuple(self._streamed_by_mod_id.values())

    def _setup_mailbox(self, overflow: Sequence[BlockUnit]) -> None:
        if not overflow or not self.uses_mailbox:
            return
        if self._mb is not None and self._mb.is_open:
            return
        max_w = max(
            (w.gpu_bytes for u in overflow for w in u.weights),
            default=_BLOCK_MAILBOX_CHUNK_BYTES,
        )
        chunk_bytes = align_up(min(_BLOCK_MAILBOX_CHUNK_BYTES, max(64, max_w)), 64)
        self._mb_chunk_bytes = chunk_bytes
        self._mb = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_items=_BLOCK_MAILBOX_MAX_ITEMS,
            max_slabs=1,
            slab_max_bytes=(chunk_bytes,),
            max_bounce_items=_BLOCK_MAILBOX_MAX_ITEMS,
            enable_evict=False,
            guard=self._guard,
        )

    def drain_mailbox(self) -> None:
        if self._mb is not None and self._mb.is_open:
            self._mb.drain()

    def restore_mailbox_if_offloaded(self) -> None:
        if self.is_offloaded:
            self._setup_mailbox(list(self._streamed_by_mod_id.values()))

    def invalidate_idle_slots(self, *, clear_readers: bool = False) -> None:
        with self._slot_lock:
            for pool in self._slots_by_layout.values():
                for s in pool:
                    if not s.in_use:
                        s.resident = None
                        if clear_readers:
                            s.has_reader = False

    def close_mailbox(self) -> None:
        mb = self._mb
        self._mb = None
        try:
            if mb is not None:
                mb.close()
        finally:
            self.invalidate_idle_slots(clear_readers=True)
            with self._slot_lock:
                self._graph_captured = False
                self._was_capturing = False

    def _graph_stage_batch(
        self,
        wids: Sequence[int],
        bufs: Sequence[torch.Tensor],
        stream: int,
    ) -> None:
        if not wids:
            return
        mb = self._mb
        if mb is None or not mb.is_open:
            raise RuntimeError("HostMailbox is not open for offloaded ModelLoader capture.")
        mb.check_error()
        copy_obj = self._streams.copy
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_obj)
            if copy_obj is not None and stream == int(copy_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        chunk_bytes = self._mb_chunk_bytes
        with torch.inference_mode(False), device_ctx(self.device), stream_ctx:
            for wid, buf in zip(wids, bufs, strict=True):
                mb.fetch_chunked_tensor(wid, buf, chunk_bytes, keep_alive=(self._guard,))

    def apply_weight_post_copy(
        self,
        w: BoundWeight,
        idx: int,
        slot: BlockBuffer,
        plan: AdapterPlan,
        stream: int,
        *,
        stage_fn: StageBatchFn | None = None,
        value_prestaged: bool = False,
    ) -> None:
        pp = plan.per_param.get(w.full_name)
        if pp is None or pp.value is None:
            base_active = slot.base_active_tensors[idx]
            assert base_active is not None, f"Missing base active buffer for {w.full_name!r}."
            slot.active_tensors[idx] = base_active
            if w.quantized is not None:
                raw_map = dict(zip(w.quantized.slot_names, slot.raw_by_weight[idx], strict=True))
                transcode_staged_on_stream(w.quantized, raw_map, base_active)
        if pp is not None:
            target = slot.base_active_tensors[idx] if value_prestaged else slot.active_tensors[idx]
            assert target is not None
            slot.active_tensors[idx] = apply_param_plan(
                target,
                pp,
                value_prestaged=value_prestaged,
                store=self.store,
                stream=stream,
                device=self.device,
                stage_fn=stage_fn,
                on_ticket=lambda tk, bufs: record_ticket(self._guard, stream, tk, bufs),
            )

    def run_post_copy_ops(
        self,
        unit: BlockUnit,
        slot: BlockBuffer,
        stream: int,
        *,
        plan: AdapterPlan,
        stage_fn: StageBatchFn | None = None,
        prestaged_value_idxs: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        copy_obj = self._streams.copy
        stream_ctx: contextlib.AbstractContextManager[object] = (
            torch.cuda.stream(copy_obj)
            if copy_obj is not None and stream == int(copy_obj.cuda_stream)
            else contextlib.nullcontext()
        )
        with torch.inference_mode(False), device_ctx(self.device), stream_ctx:
            for idx, w in enumerate(unit.weights):
                self.apply_weight_post_copy(
                    w,
                    idx,
                    slot,
                    plan,
                    stream,
                    stage_fn=stage_fn,
                    value_prestaged=idx in prestaged_value_idxs,
                )

    def setup_overflow_slots(self, overflow: Sequence[BlockUnit]) -> None:
        for unit in overflow:
            restore_unit_meta(unit)
        self._slots_by_layout.clear()
        if not overflow:
            return
        self._streams.ensure_cuda()
        by_layout: dict[tuple[object, ...], list[BlockUnit]] = {}
        for unit in overflow:
            by_layout.setdefault(unit.layout_key, []).append(unit)
        with device_ctx(self.device):
            for key, grp in by_layout.items():
                count = min(self._num_block_buffers, len(grp))
                self._slots_by_layout[key] = [
                    _allocate_stream_slot(grp[0], self.device) for _ in range(count)
                ]
        self._setup_mailbox(overflow)

    def commit_streamed(self, overflow: Sequence[BlockUnit]) -> None:
        self._streamed_by_mod_id = {id(u.module): u for u in overflow}

    def clear_streaming_slots(self) -> None:
        self._slots_by_layout.clear()

    def clear_streamed(self) -> None:
        self._streamed_by_mod_id.clear()

    # --- Streaming primitives backing `use_block()` and `stream_blocks()` ---

    def _resolve_streamed_unit(self, module: nn.Module) -> BlockUnit | None:
        raw = unwrap_module(module)
        if (unit := self._streamed_by_mod_id.get(id(raw))) is not None:
            return unit
        if id(raw) not in self._known_model_mods:
            raise ValueError(
                f"Module {type(raw).__name__} does not belong to this ModelLoader's model."
            )
        return None

    def _begin_capture_if_needed(self, copy_s: int) -> None:
        new_capture = (
            not self.store.runtime.is_stream_capturing(copy_s)
            if self._streams.copy is not None
            else not self._was_capturing
        )
        if not new_capture:
            return
        self.invalidate_idle_slots(clear_readers=True)
        with self._slot_lock:
            self._graph_captured = True
            self._was_capturing = True
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        with self._slot_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with device_ctx(self.device):
            capturing = self.store.runtime.is_stream_capturing(self._streams.compute_handle())
        if capturing:
            if self._streams.copy is None:
                with self._slot_lock:
                    self._was_capturing = False
        elif self._graph_captured:
            self.invalidate_idle_slots(clear_readers=True)

    def exit_stream_scope(self, *, exc_active: bool) -> None:
        with self._slot_lock:
            self._stream_scope_depth -= 1
            outermost = self._stream_scope_depth == 0
        if not outermost:
            return
        copy_capturing = False
        if self._streams.copy is not None:
            with device_ctx(self.device):
                copy_capturing = self.store.runtime.is_stream_capturing(self._streams.copy_handle())
                if copy_capturing or self._graph_captured:
                    # Join any unconsumed lookahead prefetch (e.g. early `break` or tail
                    # prefetch) back onto `comp_s` before invalidating idle slots.
                    comp_obj = torch.cuda.current_stream(self.device)
                    with self._slot_lock:
                        pending = [
                            s
                            for pool in self._slots_by_layout.values()
                            for s in pool
                            if not s.in_use and s.resident is not None and s.ready_event is not None
                        ]
                    for s in pending:
                        assert s.ready_event is not None
                        if exc_active:
                            with contextlib.suppress(BaseException):
                                comp_obj.wait_event(s.ready_event)
                        else:
                            comp_obj.wait_event(s.ready_event)
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on `comp_s`.
            self.invalidate_idle_slots(clear_readers=not copy_capturing)

    def _claim_slot_for_enter(self, unit: BlockUnit, key: tuple[int, int]) -> tuple[BlockBuffer, bool]:
        """Atomically claim a cache hit or reserve an idle slot for staging."""
        with self._slot_lock:
            pool = self._slots_by_layout[unit.layout_key]
            hit = next((s for s in pool if not s.in_use and s.resident == key), None)
            if hit is not None:
                hit.in_use = True
                self._stream_seq += 1
                hit.last_use = self._stream_seq
                self._stats["hits"] += 1
                return hit, True
            chosen = _pick_idle_slot(pool)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming slot available for block {unit.unit_id}."
                )
            chosen.in_use = True
            self._stats["misses"] += 1
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            chosen.resident = None
            return chosen, False

    def _claim_slot_for_prefetch(
        self, unit: BlockUnit, key: tuple[int, int], *, protected: set[int]
    ) -> BlockBuffer | None:
        """Atomically reserve an idle slot for best-effort prefetch, or return `None`."""
        with self._slot_lock:
            pool = self._slots_by_layout[unit.layout_key]
            for s in pool:
                if s.resident == key:
                    protected.add(id(s))
                    return None
            slot = _pick_idle_slot(pool, exclude=protected)
            if slot is None:
                return None
            slot.in_use = True
            if slot.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            slot.resident = None
            protected.add(id(slot))
            return slot

    def _build_stage_batch(
        self, unit: BlockUnit, slot: BlockBuffer, plan: AdapterPlan
    ) -> tuple[Sequence[int], Sequence[int], set[int]]:
        if not plan.per_param:
            return unit.flat_weight_ids, slot.raw_ptrs, set()
        wids: list[int] = []
        ptrs: list[int] = []
        prestaged: set[int] = set()
        changed = False
        for idx, w in enumerate(unit.weights):
            raws = slot.raw_by_weight[idx]
            if not raws:
                continue
            pp = plan.per_param.get(w.full_name)
            if pp is not None and pp.value is not None:
                assert pp.value.wid is not None
                assert len(raws) == 1
                wids.append(pp.value.wid)
                ptrs.append(int(raws[0].data_ptr()))
                prestaged.add(idx)
                changed = True
            else:
                for wid, buf in zip(w.weight_ids, raws, strict=True):
                    wids.append(wid)
                    ptrs.append(int(buf.data_ptr()))
        if not changed:
            return unit.flat_weight_ids, slot.raw_ptrs, set()
        return wids, ptrs, prestaged

    def _stage_slot(
        self,
        slot: BlockBuffer,
        unit: BlockUnit,
        key: tuple[int, int],
        copy_s: int,
        *,
        plan: AdapterPlan,
        wait_compute: bool,
        mark_in_use: bool,
        capturing: bool,
    ) -> None:
        # `slot` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_slot_*`.
        try:
            copy_obj = self._streams.copy
            if copy_obj is not None:
                if slot.has_reader and slot.reader_event is not None:
                    copy_obj.wait_event(slot.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_wids, stage_ptrs, prestaged = self._build_stage_batch(unit, slot, plan)
            slot_raws = [buf for raws in slot.raw_by_weight for buf in raws]
            transfer_tensors(
                self.store,
                stage_wids,
                slot_raws,
                device=self.device,
                stream=copy_s,
                ptrs=stage_ptrs,
                stage_fn=self._graph_stage_batch if capturing else None,
                on_ticket=lambda tk, bufs: record_ticket(self._guard, copy_s, tk, bufs),
            )
            self.run_post_copy_ops(
                unit,
                slot,
                copy_s,
                plan=plan,
                stage_fn=self._graph_stage_batch if capturing else None,
                prestaged_value_idxs=prestaged,
            )
            if copy_obj is not None and slot.ready_event is not None:
                slot.ready_event.record(copy_obj)
                if wait_compute:
                    torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
        except BaseException:
            with self._slot_lock:
                slot.resident = None
                slot.in_use = False
            raise
        with self._slot_lock:
            self._stream_seq += 1
            slot.last_use = self._stream_seq
            slot.resident = key
            slot.in_use = mark_in_use

    def _release_slot(self, slot: BlockBuffer, *, suppress_errors: bool = False) -> None:
        recorded = False
        try:
            with device_ctx(self.device):
                if self._streams.copy is not None and slot.reader_event is not None:
                    slot.reader_event.record(torch.cuda.current_stream(self.device))
                    recorded = True
        except BaseException:
            if not suppress_errors:
                raise
        finally:
            with self._slot_lock:
                if recorded:
                    slot.has_reader = True
                slot.in_use = False

    def _prefetch_units(
        self,
        next_units: Sequence[BlockUnit],
        *,
        plan: AdapterPlan,
        capturing: bool = False,
    ) -> None:
        if not next_units:
            return
        protected: set[int] = set()
        with device_ctx(self.device):
            copy_s = self._streams.copy_handle()
            for next_unit in next_units:
                key = (next_unit.unit_id, plan.epoch)
                slot = self._claim_slot_for_prefetch(next_unit, key, protected=protected)
                if slot is None:
                    continue
                self._stage_slot(
                    slot,
                    next_unit,
                    key,
                    copy_s,
                    plan=plan,
                    wait_compute=False,
                    mark_in_use=False,
                    capturing=capturing,
                )

    def _resolve_prefetch_units(
        self,
        prefetch_mods: tuple[nn.Module, ...],
        *,
        skip_unit_id: int | None = None,
    ) -> tuple[BlockUnit, ...]:
        if not prefetch_mods:
            return ()
        units: list[BlockUnit] = []
        seen: set[int] = set()
        if skip_unit_id is not None:
            seen.add(skip_unit_id)
        for mod in prefetch_mods:
            p_unit = self._resolve_streamed_unit(mod)
            if p_unit is not None and p_unit.unit_id not in seen:
                seen.add(p_unit.unit_id)
                units.append(p_unit)
        return tuple(units)

    def _prepare_enter(
        self,
        unit: BlockUnit | None,
        prefetch_units: tuple[BlockUnit, ...],
        *,
        copy_s: int,
        capturing: bool,
        allow_capture_prefetch: bool,
    ) -> tuple[BlockUnit, ...]:
        if self._mb is not None:
            self._mb.check_error()
        if not capturing:
            with self._slot_lock:
                self._was_capturing = False
                outside_scope = self._graph_captured and self._stream_scope_depth == 0
            if outside_scope:
                self.invalidate_idle_slots(clear_readers=True)
                return ()
            return prefetch_units
        eff_prefetch = prefetch_units if allow_capture_prefetch else ()
        if unit is None and not eff_prefetch:
            return ()
        if self._mb is None or not self._mb.is_open:
            raise RuntimeError(
                "HostMailbox is not open for offloaded ModelLoader capture."
            )
        self._begin_capture_if_needed(copy_s)
        return eff_prefetch

    @contextlib.contextmanager
    def enter_module(
        self,
        module: nn.Module,
        *,
        plan: AdapterPlan,
        prefetch_mods: tuple[nn.Module, ...] = (),
        allow_capture_prefetch: bool = False,
    ) -> Generator[None]:
        if not self._streamed_by_mod_id:
            yield
            return

        unit = self._resolve_streamed_unit(module)
        raw_prefetch = self._resolve_prefetch_units(
            prefetch_mods, skip_unit_id=None if unit is None else unit.unit_id
        )
        slot: BlockBuffer | None = None
        with device_ctx(self.device):
            comp_s = self._streams.compute_handle()
            copy_s = self._streams.copy_handle()
            capturing = self.store.runtime.is_stream_capturing(comp_s)
            prefetch_units = self._prepare_enter(
                unit,
                raw_prefetch,
                copy_s=copy_s,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if unit is None:
                self._prefetch_units(prefetch_units, plan=plan, capturing=capturing)
            else:
                key = (unit.unit_id, plan.epoch)
                slot, is_hit = self._claim_slot_for_enter(unit, key)
                if is_hit:
                    try:
                        if self._streams.copy is not None and slot.ready_event is not None:
                            torch.cuda.current_stream(self.device).wait_event(slot.ready_event)
                    except BaseException:
                        with self._slot_lock:
                            slot.in_use = False
                        raise
                else:
                    self._stage_slot(
                        slot,
                        unit,
                        key,
                        copy_s,
                        plan=plan,
                        wait_compute=True,
                        mark_in_use=True,
                        capturing=capturing,
                    )
                try:
                    install_slot(unit, slot)
                    self._prefetch_units(prefetch_units, plan=plan, capturing=capturing)
                except BaseException:
                    self._release_slot(slot, suppress_errors=True)
                    raise

        if slot is None:
            yield
            return
        exc_active = False
        try:
            yield
        except BaseException:
            exc_active = True
            raise
        finally:
            self._release_slot(slot, suppress_errors=exc_active)
