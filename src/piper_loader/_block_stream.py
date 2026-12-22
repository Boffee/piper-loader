"""Internal whole-block streaming buffer manager, prefetch scheduler, and graph-capture engine."""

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

_BLOCK_MAILBOX_SEGMENT_BYTES = 1024 * 1024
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
    vram_bytes: int
    entry_ids: tuple[int, ...]
    owned_mem_entry_ids: tuple[int, ...] = ()
    quantized: RegisteredQuantized | None = None
    is_meta: bool = False


@dataclass
class BlockSpec:
    block_id: int
    module: nn.Module
    layout_key: tuple[object, ...]
    weights: tuple[BoundWeight, ...]
    flat_entry_ids: tuple[int, ...]
    vram_bytes: int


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


def restore_block_meta(block: BlockSpec) -> None:
    with torch.inference_mode(False):
        for w in block.weights:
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


def _allocate_stream_buffer(block: BlockSpec, device: torch.device) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_ptrs: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for w in block.weights:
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


def _pick_idle_buffer(
    bufs: Sequence[BlockBuffer], *, exclude: frozenset[int] | set[int] = frozenset()
) -> BlockBuffer | None:
    best_lru: BlockBuffer | None = None
    for b in bufs:
        if b.in_use or id(b) in exclude:
            continue
        if b.resident is None:
            return b
        if best_lru is None or b.last_use < best_lru.last_use:
            best_lru = b
    return best_lru


def install_buffer(block: BlockSpec, buf: BlockBuffer) -> None:
    for w, tensor in zip(block.weights, buf.active_tensors, strict=True):
        set_targets(w.targets, tensor)


def record_ticket(
    guard: EntryGuard,
    stream: int,
    ticket: int,
    keep_alive: Sequence[object] | None = None,
) -> None:
    if ticket != 0:
        guard.record_ticket(stream, ticket, keep_alive)


class BlockStreamer:
    """Ping-pong GPU streaming buffer manager, prefetch scheduler, and capture mailbox for `BlockLoader`."""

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
        self._mb_segment_bytes = _BLOCK_MAILBOX_SEGMENT_BYTES

        self._known_model_mods: frozenset[int] = frozenset()
        self._buffers_by_layout: dict[tuple[object, ...], list[BlockBuffer]] = {}
        self._streamed_by_mod_id: dict[int, BlockSpec] = {}

        self._graph_captured = self._was_capturing = False
        self._buffer_lock = threading.Lock()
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
        with self._buffer_lock:
            return (
                bool(self._buffers_by_layout)
                or bool(self._streamed_by_mod_id)
                or (self._mb is not None and self._mb.is_open)
            )

    def has_active_stream(self) -> bool:
        with self._buffer_lock:
            return any(b.in_use for bufs in self._buffers_by_layout.values() for b in bufs)

    def snapshot_stats(self) -> dict[str, int]:
        with self._buffer_lock:
            return dict(self._stats)

    def streamed_blocks(self) -> tuple[BlockSpec, ...]:
        return tuple(self._streamed_by_mod_id.values())

    def _setup_mailbox(self, overflow: Sequence[BlockSpec]) -> None:
        if not overflow or not self.uses_mailbox:
            return
        if self._mb is not None and self._mb.is_open:
            return
        max_w = max(
            (w.vram_bytes for blk in overflow for w in blk.weights),
            default=_BLOCK_MAILBOX_SEGMENT_BYTES,
        )
        segment_bytes = align_up(min(_BLOCK_MAILBOX_SEGMENT_BYTES, max(64, max_w)), 64)
        self._mb_segment_bytes = segment_bytes
        self._mb = MailboxHandle(
            self.store,
            self.device,
            num_slots=2,
            max_items=_BLOCK_MAILBOX_MAX_ITEMS,
            max_slabs=1,
            max_slab_bytes=(segment_bytes,),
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

    def invalidate_idle_buffers(self, *, clear_readers: bool = False) -> None:
        with self._buffer_lock:
            for bufs in self._buffers_by_layout.values():
                for b in bufs:
                    if not b.in_use:
                        b.resident = None
                        if clear_readers:
                            b.has_reader = False

    def close_mailbox(self) -> None:
        mb = self._mb
        self._mb = None
        try:
            if mb is not None:
                mb.close()
        finally:
            self.invalidate_idle_buffers(clear_readers=True)
            with self._buffer_lock:
                self._graph_captured = False
                self._was_capturing = False

    def _graph_stage_batch(
        self,
        entry_ids: Sequence[int],
        bufs: Sequence[torch.Tensor],
        stream: int,
    ) -> None:
        if not entry_ids:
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
        segment_bytes = self._mb_segment_bytes
        with torch.inference_mode(False), device_ctx(self.device), stream_ctx:
            for entry_id, buf in zip(entry_ids, bufs, strict=True):
                mb.fetch_segmented_tensor(entry_id, buf, segment_bytes, keep_alive=(self._guard,))

    def apply_weight_post_copy(
        self,
        w: BoundWeight,
        idx: int,
        buf: BlockBuffer,
        plan: AdapterPlan,
        stream: int,
        *,
        stage_fn: StageBatchFn | None = None,
        value_prestaged: bool = False,
    ) -> None:
        pp = plan.per_param.get(w.full_name)
        if pp is None or pp.value is None:
            base_active = buf.base_active_tensors[idx]
            assert base_active is not None, f"Missing base active buffer for {w.full_name!r}."
            buf.active_tensors[idx] = base_active
            if w.quantized is not None:
                raw_map = dict(zip(w.quantized.slot_names, buf.raw_by_weight[idx], strict=True))
                transcode_staged_on_stream(w.quantized, raw_map, base_active)
        if pp is not None:
            target = buf.base_active_tensors[idx] if value_prestaged else buf.active_tensors[idx]
            assert target is not None
            buf.active_tensors[idx] = apply_param_plan(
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
        block: BlockSpec,
        buf: BlockBuffer,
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
            for idx, w in enumerate(block.weights):
                self.apply_weight_post_copy(
                    w,
                    idx,
                    buf,
                    plan,
                    stream,
                    stage_fn=stage_fn,
                    value_prestaged=idx in prestaged_value_idxs,
                )

    def setup_overflow_buffers(self, overflow: Sequence[BlockSpec]) -> None:
        for block in overflow:
            restore_block_meta(block)
        self._buffers_by_layout.clear()
        if not overflow:
            return
        self._streams.ensure_cuda()
        by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
        for block in overflow:
            by_layout.setdefault(block.layout_key, []).append(block)
        with device_ctx(self.device):
            for key, grp in by_layout.items():
                count = min(self._num_block_buffers, len(grp))
                self._buffers_by_layout[key] = [
                    _allocate_stream_buffer(grp[0], self.device) for _ in range(count)
                ]
        self._setup_mailbox(overflow)

    def commit_streamed(self, overflow: Sequence[BlockSpec]) -> None:
        self._streamed_by_mod_id = {id(blk.module): blk for blk in overflow}

    def clear_streaming_buffers(self) -> None:
        self._buffers_by_layout.clear()

    def clear_streamed(self) -> None:
        self._streamed_by_mod_id.clear()

    # --- Streaming primitives backing `use_block()` and `stream_blocks()` ---

    def _resolve_streamed_block(self, module: nn.Module) -> BlockSpec | None:
        raw = unwrap_module(module)
        if (block := self._streamed_by_mod_id.get(id(raw))) is not None:
            return block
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
        self.invalidate_idle_buffers(clear_readers=True)
        with self._buffer_lock:
            self._graph_captured = True
            self._was_capturing = True
        self._streams.fork_copy_from_compute()

    def enter_stream_scope(self) -> None:
        with self._buffer_lock:
            outermost = self._stream_scope_depth == 0
            self._stream_scope_depth += 1
        if not outermost:
            return
        with device_ctx(self.device):
            capturing = self.store.runtime.is_stream_capturing(self._streams.compute_handle())
        if capturing:
            if self._streams.copy is None:
                with self._buffer_lock:
                    self._was_capturing = False
        elif self._graph_captured:
            self.invalidate_idle_buffers(clear_readers=True)

    def exit_stream_scope(self, *, exc_active: bool) -> None:
        with self._buffer_lock:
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
                    # prefetch) back onto `comp_s` before invalidating idle buffers.
                    comp_obj = torch.cuda.current_stream(self.device)
                    with self._buffer_lock:
                        pending = [
                            b
                            for bufs in self._buffers_by_layout.values()
                            for b in bufs
                            if not b.in_use and b.resident is not None and b.ready_event is not None
                        ]
                    for b in pending:
                        assert b.ready_event is not None
                        if exc_active:
                            with contextlib.suppress(BaseException):
                                comp_obj.wait_event(b.ready_event)
                        else:
                            comp_obj.wait_event(b.ready_event)
        if self._graph_captured:
            # Keep `has_reader` intact while still inside an active capture so sequential
            # `stream()` loops sharing a layout still wait for prior readers on `comp_s`.
            self.invalidate_idle_buffers(clear_readers=not copy_capturing)

    def _claim_buffer_for_enter(self, block: BlockSpec, key: tuple[int, int]) -> tuple[BlockBuffer, bool]:
        """Atomically claim a cache hit or reserve an idle buffer for staging."""
        with self._buffer_lock:
            bufs = self._buffers_by_layout[block.layout_key]
            hit = next((b for b in bufs if not b.in_use and b.resident == key), None)
            if hit is not None:
                hit.in_use = True
                self._stream_seq += 1
                hit.last_use = self._stream_seq
                self._stats["hits"] += 1
                return hit, True
            chosen = _pick_idle_buffer(bufs)
            if chosen is None:
                raise RuntimeError(
                    f"No idle GPU streaming buffer available for block {block.block_id}."
                )
            chosen.in_use = True
            self._stats["misses"] += 1
            if chosen.resident is not None:
                self._stats["evictions"] += 1
            chosen.resident = None
            return chosen, False

    def _claim_buffer_for_prefetch(
        self, block: BlockSpec, key: tuple[int, int], *, protected: set[int]
    ) -> BlockBuffer | None:
        """Atomically reserve an idle buffer for best-effort prefetch, or return `None`."""
        with self._buffer_lock:
            bufs = self._buffers_by_layout[block.layout_key]
            for b in bufs:
                if b.resident == key:
                    protected.add(id(b))
                    return None
            buf = _pick_idle_buffer(bufs, exclude=protected)
            if buf is None:
                return None
            buf.in_use = True
            if buf.resident is not None:
                self._stats["evictions"] += 1
            self._stats["prefetches"] += 1
            buf.resident = None
            protected.add(id(buf))
            return buf

    def _build_stage_batch(
        self, block: BlockSpec, buf: BlockBuffer, plan: AdapterPlan
    ) -> tuple[Sequence[int], Sequence[int], set[int]]:
        if not plan.per_param:
            return block.flat_entry_ids, buf.raw_ptrs, set()
        entry_ids: list[int] = []
        ptrs: list[int] = []
        prestaged: set[int] = set()
        changed = False
        for idx, w in enumerate(block.weights):
            raws = buf.raw_by_weight[idx]
            if not raws:
                continue
            pp = plan.per_param.get(w.full_name)
            if pp is not None and pp.value is not None:
                assert pp.value.entry_id is not None
                assert len(raws) == 1
                entry_ids.append(pp.value.entry_id)
                ptrs.append(int(raws[0].data_ptr()))
                prestaged.add(idx)
                changed = True
            else:
                for entry_id, raw_buf in zip(w.entry_ids, raws, strict=True):
                    entry_ids.append(entry_id)
                    ptrs.append(int(raw_buf.data_ptr()))
        if not changed:
            return block.flat_entry_ids, buf.raw_ptrs, set()
        return entry_ids, ptrs, prestaged

    def _stage_buffer(
        self,
        buf: BlockBuffer,
        block: BlockSpec,
        key: tuple[int, int],
        copy_s: int,
        *,
        plan: AdapterPlan,
        wait_compute: bool,
        mark_in_use: bool,
        capturing: bool,
    ) -> None:
        # `buf` is exclusively reserved (`in_use=True`, `resident=None`) by `_claim_buffer_*`.
        try:
            copy_obj = self._streams.copy
            if copy_obj is not None:
                if buf.has_reader and buf.reader_event is not None:
                    copy_obj.wait_event(buf.reader_event)
                if not capturing and self._graph_captured:
                    self._streams.fork_copy_from_compute()
            stage_entry_ids, stage_ptrs, prestaged = self._build_stage_batch(block, buf, plan)
            buf_raws = [raw for raws in buf.raw_by_weight for raw in raws]
            transfer_tensors(
                self.store,
                stage_entry_ids,
                buf_raws,
                device=self.device,
                stream=copy_s,
                ptrs=stage_ptrs,
                stage_fn=self._graph_stage_batch if capturing else None,
                on_ticket=lambda tk, bufs: record_ticket(self._guard, copy_s, tk, bufs),
            )
            self.run_post_copy_ops(
                block,
                buf,
                copy_s,
                plan=plan,
                stage_fn=self._graph_stage_batch if capturing else None,
                prestaged_value_idxs=prestaged,
            )
            if copy_obj is not None and buf.ready_event is not None:
                buf.ready_event.record(copy_obj)
                if wait_compute:
                    torch.cuda.current_stream(self.device).wait_event(buf.ready_event)
        except BaseException:
            with self._buffer_lock:
                buf.resident = None
                buf.in_use = False
            raise
        with self._buffer_lock:
            self._stream_seq += 1
            buf.last_use = self._stream_seq
            buf.resident = key
            buf.in_use = mark_in_use

    def _release_buffer(self, buf: BlockBuffer, *, suppress_errors: bool = False) -> None:
        recorded = False
        try:
            with device_ctx(self.device):
                if self._streams.copy is not None and buf.reader_event is not None:
                    buf.reader_event.record(torch.cuda.current_stream(self.device))
                    recorded = True
        except BaseException:
            if not suppress_errors:
                raise
        finally:
            with self._buffer_lock:
                if recorded:
                    buf.has_reader = True
                buf.in_use = False

    def _prefetch_blocks(
        self,
        next_blocks: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        capturing: bool = False,
    ) -> None:
        if not next_blocks:
            return
        protected: set[int] = set()
        with device_ctx(self.device):
            copy_s = self._streams.copy_handle()
            for next_block in next_blocks:
                key = (next_block.block_id, plan.version)
                buf = self._claim_buffer_for_prefetch(next_block, key, protected=protected)
                if buf is None:
                    continue
                self._stage_buffer(
                    buf,
                    next_block,
                    key,
                    copy_s,
                    plan=plan,
                    wait_compute=False,
                    mark_in_use=False,
                    capturing=capturing,
                )

    def _resolve_prefetch_blocks(
        self,
        prefetch_mods: tuple[nn.Module, ...],
        *,
        skip_block_id: int | None = None,
    ) -> tuple[BlockSpec, ...]:
        if not prefetch_mods:
            return ()
        blocks: list[BlockSpec] = []
        seen: set[int] = set()
        if skip_block_id is not None:
            seen.add(skip_block_id)
        for mod in prefetch_mods:
            p_block = self._resolve_streamed_block(mod)
            if p_block is not None and p_block.block_id not in seen:
                seen.add(p_block.block_id)
                blocks.append(p_block)
        return tuple(blocks)

    def _prepare_enter(
        self,
        block: BlockSpec | None,
        prefetch_blocks: tuple[BlockSpec, ...],
        *,
        copy_s: int,
        capturing: bool,
        allow_capture_prefetch: bool,
    ) -> tuple[BlockSpec, ...]:
        if self._mb is not None:
            self._mb.check_error()
        if not capturing:
            with self._buffer_lock:
                self._was_capturing = False
                outside_scope = self._graph_captured and self._stream_scope_depth == 0
            if outside_scope:
                self.invalidate_idle_buffers(clear_readers=True)
                return ()
            return prefetch_blocks
        eff_prefetch = prefetch_blocks if allow_capture_prefetch else ()
        if block is None and not eff_prefetch:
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

        block = self._resolve_streamed_block(module)
        raw_prefetch = self._resolve_prefetch_blocks(
            prefetch_mods, skip_block_id=None if block is None else block.block_id
        )
        buf: BlockBuffer | None = None
        with device_ctx(self.device):
            comp_s = self._streams.compute_handle()
            copy_s = self._streams.copy_handle()
            capturing = self.store.runtime.is_stream_capturing(comp_s)
            prefetch_blocks = self._prepare_enter(
                block,
                raw_prefetch,
                copy_s=copy_s,
                capturing=capturing,
                allow_capture_prefetch=allow_capture_prefetch,
            )
            if block is None:
                self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
            else:
                key = (block.block_id, plan.version)
                buf, is_hit = self._claim_buffer_for_enter(block, key)
                if is_hit:
                    try:
                        if self._streams.copy is not None and buf.ready_event is not None:
                            torch.cuda.current_stream(self.device).wait_event(buf.ready_event)
                    except BaseException:
                        with self._buffer_lock:
                            buf.in_use = False
                        raise
                else:
                    self._stage_buffer(
                        buf,
                        block,
                        key,
                        copy_s,
                        plan=plan,
                        wait_compute=True,
                        mark_in_use=True,
                        capturing=capturing,
                    )
                try:
                    install_buffer(block, buf)
                    self._prefetch_blocks(prefetch_blocks, plan=plan, capturing=capturing)
                except BaseException:
                    self._release_buffer(buf, suppress_errors=True)
                    raise

        if buf is None:
            yield
            return
        exc_active = False
        try:
            yield
        except BaseException:
            exc_active = True
            raise
        finally:
            self._release_buffer(buf, suppress_errors=exc_active)
