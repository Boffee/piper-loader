"""Internal resident + whole-block loader over `HostStore` and `BlockStreamer`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._adapters import AdapterPlan
from ._block_stream import (
    BlockBuffer,
    BlockSpec,
    BlockStreamer,
    BoundWeight,
    alloc_base_weight,
    install_buffer,
    placeholder_meta,
    record_ticket,
    restore_block_meta,
    unwrap_module,
)
from ._packing import ParamTarget, run_best_effort, set_targets
from ._quantized import (
    meta_active_for_spec,
    register_quantized,
    tensor_storage_bytes,
    validate_cpu_slots_if_required,
)
from ._staging import (
    EntryGuard,
    StreamPair,
    device_ctx,
    register_source,
    transfer_tensors,
)
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec
from .host_store import HostStore

__all__ = [
    "BlockLoader",
    "BoundWeight",
    "EntryGuard",
    "bind_weight",
    "unwrap_module",
]


def _layout_key(weights: Sequence[BoundWeight]) -> tuple[object, ...]:
    parts: list[object] = []
    for w in weights:
        q = w.quantized
        q_key = (
            None
            if q is None
            else (
                q.spec.weight_type,
                q.resolved_active_type,
                q.slot_names,
                q.slot_shapes,
                q.slot_dtypes,
                tuple(sorted((k, repr(v)) for k, v in q.spec.metadata.items())),
            )
        )
        parts.append((w.rel_name, w.shape, w.dtype, w.is_meta, q_key))
    return tuple(parts)


def _streaming_bytes(blocks: Sequence[BlockSpec], buffers_per_layout: int) -> int:
    by_layout: dict[tuple[object, ...], list[BlockSpec]] = {}
    for blk in blocks:
        by_layout.setdefault(blk.layout_key, []).append(blk)
    return sum(
        min(buffers_per_layout, len(grp)) * grp[0].vram_bytes for grp in by_layout.values()
    )


def _meta_tensor_for_value(val: CheckpointValue) -> torch.Tensor:
    if isinstance(val, QuantizedWeightSpec):
        return meta_active_for_spec(val)
    return torch.empty(tuple(val.shape), dtype=val.dtype, device="meta")


def _allocate_resident_buffer(
    block: BlockSpec,
    device: torch.device,
    *,
    plan: AdapterPlan,
) -> BlockBuffer:
    raw_by_weight: list[tuple[torch.Tensor, ...]] = []
    raw_ptrs: list[int] = []
    base_active_tensors: list[torch.Tensor | None] = []
    active_tensors: list[torch.Tensor] = []
    with torch.inference_mode(False):
        for w in block.weights:
            pp = plan.per_param.get(w.full_name)
            if pp is not None and pp.value is not None:
                raw_by_weight.append(())
                base_active_tensors.append(None)
                active_tensors.append(
                    _meta_tensor_for_value(pp.value.source)
                    if device.type == "meta"
                    else torch.empty((), dtype=w.dtype, device="meta")
                )
            else:
                raws, active = alloc_base_weight(w, device)
                raw_by_weight.append(raws)
                raw_ptrs.extend(int(t.data_ptr()) for t in raws)
                base_active_tensors.append(active)
                active_tensors.append(active)
    return BlockBuffer(
        raw_by_weight=raw_by_weight,
        raw_ptrs=tuple(raw_ptrs),
        base_active_tensors=base_active_tensors,
        active_tensors=active_tensors,
    )


def _buffer_vram_bytes(block: BlockSpec, buf: BlockBuffer, *, is_meta_device: bool) -> int:
    total = 0
    for w, base_active, active in zip(
        block.weights, buf.base_active_tensors, buf.active_tensors, strict=True
    ):
        if base_active is not None:
            if w.is_meta:
                if active.device.type != "meta":
                    total += tensor_storage_bytes(active)
            else:
                total += w.vram_bytes
        elif is_meta_device or active.device.type != "meta":
            total += tensor_storage_bytes(active)
    return total


def bind_weight(
    store: HostStore,
    *,
    full_name: str,
    rel_name: str,
    targets: tuple[ParamTarget, ...],
    cur_tensor: torch.Tensor,
    src: CheckpointValue | None,
) -> BoundWeight:
    ph_shape, ph_dtype = tuple(cur_tensor.shape), cur_tensor.dtype
    if src is None:
        return BoundWeight(
            full_name, rel_name, targets, ph_shape, ph_dtype, ph_shape, ph_dtype, 0, (), is_meta=True
        )
    if isinstance(src, (QuantizedWeightSpec, QuantizedWeight)):
        if isinstance(src, QuantizedWeightSpec):
            reg, sh, dt = register_quantized(store, src), ph_shape, torch.uint8
        else:
            reg, sh, dt = (
                register_quantized(store, QuantizedWeightSpec.from_weight(src)),
                tuple(src.shape),
                src.dtype,
            )
        return BoundWeight(
            full_name,
            rel_name,
            targets,
            sh,
            dt,
            ph_shape,
            ph_dtype,
            reg.vram_bytes,
            reg.slot_entry_ids,
            owned_mem_entry_ids=reg.owned_mem_entry_ids,
            quantized=reg,
        )
    sh, dt, nb = (
        (src.shape, src.dtype, src.nbytes)
        if isinstance(src, FileTensor)
        else (tuple(src.shape), src.dtype, src.nbytes)
    )
    owned: list[int] = []
    entry_id = register_source(store, src, owned)
    return BoundWeight(
        full_name,
        rel_name,
        targets,
        sh,
        dt,
        ph_shape,
        ph_dtype,
        nb,
        (entry_id,),
        owned_mem_entry_ids=tuple(owned),
    )


def _make_block(block_id: int, module: nn.Module, weights: Sequence[BoundWeight]) -> BlockSpec:
    return BlockSpec(
        block_id=block_id,
        module=module,
        layout_key=_layout_key(weights),
        weights=tuple(weights),
        flat_entry_ids=tuple(eid for w in weights for eid in w.entry_ids),
        vram_bytes=sum(w.vram_bytes for w in weights),
    )


class BlockLoader:
    """Resident + sequential whole-block ping-pong streaming loader over `HostStore` + `HostMailbox`."""

    def __init__(
        self,
        store: HostStore,
        device: torch.device,
        *,
        num_block_buffers: int,
        guard: EntryGuard,
    ) -> None:
        self.store = store
        self.device = device
        self._guard = guard
        self._num_block_buffers = num_block_buffers
        self._streams = StreamPair(device)
        self.streamer = BlockStreamer(
            store, device, self._streams, guard, num_block_buffers=num_block_buffers
        )

        self._resident_block: BlockSpec | None = None
        self._offload_blocks: list[BlockSpec] = []
        self._offload_weights_by_name: dict[str, BoundWeight] = {}

        self._resident_buffers: dict[int, tuple[BlockSpec, BlockBuffer]] = {}
        self._num_resident = 0
        self._dirty_resident_params: set[str] = set()
        self._closed = False

    def configure_blocks(
        self,
        root_model: nn.Module,
        resident_weights: Sequence[BoundWeight],
        offload_blocks: Sequence[tuple[nn.Module, Sequence[BoundWeight]]],
        *,
        known_model_mods: frozenset[int],
    ) -> None:
        self.streamer.set_known_model_mods(known_model_mods)
        next_block_id = 0
        if resident_weights:
            self._resident_block = _make_block(next_block_id, root_model, resident_weights)
            next_block_id += 1
        for blk, wlist in offload_blocks:
            if wlist:
                block = _make_block(next_block_id, blk, wlist)
                self._offload_blocks.append(block)
                for w in block.weights:
                    self._offload_weights_by_name[w.full_name] = w
                next_block_id += 1

    def validate_value_target(self, param_name: str, val: CheckpointValue) -> None:
        """Fail fast on adapter `value` entries incompatible with offloaded block layouts."""
        w = self._offload_weights_by_name.get(param_name)
        if w is None or w.is_meta:
            return
        if w.quantized is not None or isinstance(val, QuantizedWeightSpec):
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {param_name!r} "
                "cannot replace or introduce a quantized weight; keep the parameter resident "
                "(outside offload_blocks=) or bind it as a meta (`None`) placeholder."
            )
        if tuple(val.shape) != w.shape or val.dtype is not w.dtype:
            raise ValueError(
                f"Complete-value adapter entry for offloaded concrete parameter {param_name!r} "
                f"must match base shape {w.shape} and dtype {w.dtype}; got shape "
                f"{tuple(val.shape)} and dtype {val.dtype}. Keep the parameter resident "
                "(outside offload_blocks=) for shape- or dtype-changing replacements."
            )

    # --- Sizing and status --------------------------------------------------

    @property
    def base_vram_bytes(self) -> int:
        return 0 if self._resident_block is None else self._resident_block.vram_bytes

    def vram_bytes_for(self, num_resident: int) -> int:
        return (
            self.base_vram_bytes
            + sum(blk.vram_bytes for blk in self._offload_blocks[:num_resident])
            + _streaming_bytes(self._offload_blocks[num_resident:], self._num_block_buffers)
        )

    @property
    def full_vram_bytes(self) -> int:
        return self.base_vram_bytes + sum(blk.vram_bytes for blk in self._offload_blocks)

    @property
    def min_vram_bytes(self) -> int:
        return self.vram_bytes_for(0)

    @property
    def vram_bytes(self) -> int:
        is_meta_dev = self.device.type == "meta"
        resident_bytes = sum(
            _buffer_vram_bytes(block, buf, is_meta_device=is_meta_dev)
            for block, buf in self._resident_buffers.values()
        )
        streaming_bytes = (
            _streaming_bytes(self._offload_blocks[self._num_resident :], self._num_block_buffers)
            if self.streamer.is_offloaded
            else 0
        )
        return resident_bytes + streaming_bytes

    @property
    def is_offloaded(self) -> bool:
        return self.streamer.is_offloaded

    @property
    def has_active_stream(self) -> bool:
        return self.streamer.has_active_stream()

    @property
    def active_stream_label(self) -> str:
        return "a streamed block"

    @property
    def num_resident_blocks(self) -> int:
        return self._num_resident

    @property
    def num_streamed_blocks(self) -> int:
        return self.streamer.num_streamed_blocks

    @property
    def num_offload_blocks(self) -> int:
        return len(self._offload_blocks)

    @property
    def needs_adapter_refresh(self) -> bool:
        return bool(self._dirty_resident_params) or (
            self.streamer.uses_mailbox
            and self.streamer.is_offloaded
            and not self.streamer.has_open_mailbox
        )

    def plan_num_resident(self, block_budget: int) -> int:
        n = len(self._offload_blocks)
        resident_bytes = self.base_vram_bytes + sum(blk.vram_bytes for blk in self._offload_blocks)
        if resident_bytes <= block_budget:
            return n
        for cand in range(n - 1, -1, -1):
            resident_bytes -= self._offload_blocks[cand].vram_bytes
            if (
                resident_bytes
                + _streaming_bytes(self._offload_blocks[cand:], self._num_block_buffers)
                <= block_budget
            ):
                return cand
        return 0

    # --- Device, stream, and resident-loading helpers -----------------------

    def _sync_compute_stream(self) -> None:
        if self.device.type == "cuda":
            with device_ctx(self.device):
                torch.cuda.current_stream(self.device).synchronize()

    def _drain_pending_tickets(self) -> None:
        pending = self._guard.pending_tickets()
        first_err: BaseException | None = None
        for stream, ticket in pending:
            try:
                self.store._sync_ticket(ticket, device=self.device)
                self._guard.clear_ticket(stream, ticket)
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    def _transfer_buffers(
        self,
        entry_ids: Sequence[int],
        bufs: Sequence[torch.Tensor],
        *,
        stream: int,
        sync: bool,
    ) -> None:
        transfer_tensors(
            self.store,
            entry_ids,
            bufs,
            device=self.device,
            stream=stream,
            on_ticket=lambda tk, b: record_ticket(self._guard, stream, tk, b),
        )
        if sync:
            self._drain_pending_tickets()

    def _resident_adapter_entry_ids_to_cool(
        self,
        plan: AdapterPlan,
        resident_param_names: Iterable[str],
        overflow_blocks: Sequence[BlockSpec],
    ) -> list[int]:
        ad_entry_ids = plan.entry_ids(resident_param_names)
        if not ad_entry_ids or not overflow_blocks:
            return ad_entry_ids
        streamed_names = {w.full_name for blk in overflow_blocks for w in blk.weights}
        streamed_ad_entry_ids = set(plan.entry_ids(streamed_names))
        return [eid for eid in ad_entry_ids if eid not in streamed_ad_entry_ids]

    def _load_resident_blocks(
        self,
        blocks: Sequence[BlockSpec],
        *,
        plan: AdapterPlan,
        overflow_blocks: Sequence[BlockSpec] = (),
    ) -> None:
        if not blocks:
            return
        with torch.inference_mode(False), device_ctx(self.device):
            stream = self._streams.compute_handle()
            entry_ids: list[int] = []
            bufs: list[torch.Tensor] = []
            allocated: list[tuple[BlockSpec, BlockBuffer]] = []
            for block in blocks:
                buf = _allocate_resident_buffer(block, self.device, plan=plan)
                allocated.append((block, buf))
                for idx, w in enumerate(block.weights):
                    raws = buf.raw_by_weight[idx]
                    if not raws:
                        continue
                    for eid, raw_buf in zip(w.entry_ids, raws, strict=True):
                        entry_ids.append(eid)
                        bufs.append(raw_buf)

            if self.device.type != "meta":
                self._transfer_buffers(entry_ids, bufs, stream=stream, sync=True)
            for block, buf in allocated:
                if self.device.type != "meta":
                    self.streamer.run_post_copy_ops(block, buf, stream, plan=plan)
                install_buffer(block, buf)
                self._resident_buffers[block.block_id] = (block, buf)
            self._drain_pending_tickets()
            self._sync_compute_stream()
            if self.device.type != "meta":
                cool_entry_ids = list(entry_ids) + self._resident_adapter_entry_ids_to_cool(
                    plan,
                    (w.full_name for blk in blocks for w in blk.weights),
                    overflow_blocks,
                )
                if cool_entry_ids:
                    self.store._cool_entries(cool_entry_ids)

    # --- Step-boundary load, resize, adapter refresh, and teardown ----------

    def validate_all_cpu_slots(self) -> None:
        blocks = (
            ([self._resident_block] if self._resident_block is not None else [])
            + self._offload_blocks
        )
        for block in blocks:
            for w in block.weights:
                if w.quantized is not None:
                    validate_cpu_slots_if_required(self.store, w.quantized)

    def _has_gpu_state(self) -> bool:
        return (
            bool(self._resident_buffers)
            or self.streamer.has_gpu_state
            or self._guard.has_pending_tickets()
            or self._num_resident != 0
            or bool(self._dirty_resident_params)
        )

    def load(self, num_resident: int, *, plan: AdapterPlan) -> None:
        overflow = self._offload_blocks[num_resident:]
        to_load = (
            [self._resident_block] if self._resident_block is not None else []
        ) + self._offload_blocks[:num_resident]
        if to_load:
            self._load_resident_blocks(to_load, plan=plan, overflow_blocks=overflow)
        elif overflow:
            self._sync_compute_stream()
        self.streamer.setup_overflow_buffers(overflow)
        self._dirty_resident_params.clear()
        self._num_resident = num_resident
        self.streamer.commit_streamed(overflow)

    def resize(self, new_num_resident: int, *, plan: AdapterPlan) -> None:
        old_num_resident = self._num_resident
        if new_num_resident == old_num_resident:
            return
        # Free old streaming buffers before allocating newly resident blocks to lower peak VRAM.
        self.streamer.close_mailbox()
        self.streamer.clear_streaming_buffers()
        overflow = self._offload_blocks[new_num_resident:]
        if new_num_resident < old_num_resident:
            for block in self._offload_blocks[new_num_resident:old_num_resident]:
                self._resident_buffers.pop(block.block_id, None)
        else:
            self._load_resident_blocks(
                self._offload_blocks[old_num_resident:new_num_resident],
                plan=plan,
                overflow_blocks=overflow,
            )
        self.streamer.setup_overflow_buffers(overflow)
        self._num_resident = new_num_resident
        self.streamer.commit_streamed(overflow)

    def _drain_streams(self, *, invalidate_buffers: bool = False) -> None:
        self._streams.sync_all()
        self._drain_pending_tickets()
        if invalidate_buffers:
            self.streamer.invalidate_idle_buffers(clear_readers=True)

    def drain(self) -> None:
        if self._closed or not self._has_gpu_state():
            return
        run_best_effort((self.streamer.drain_mailbox, self._drain_streams))

    def all_entry_ids(self) -> list[int]:
        entry_ids: list[int] = []
        if self._resident_block is not None:
            entry_ids.extend(self._resident_block.flat_entry_ids)
        for block in self._offload_blocks:
            entry_ids.extend(block.flat_entry_ids)
        return entry_ids

    def unload(self) -> None:
        if not self._has_gpu_state():
            return

        def _clear_state() -> None:
            self.streamer.clear_streaming_buffers()
            self._resident_buffers.clear()
            self.streamer.clear_streamed()
            self._dirty_resident_params.clear()
            self._num_resident = 0
            if self._resident_block is not None:
                restore_block_meta(self._resident_block)
            for block in self._offload_blocks:
                restore_block_meta(block)
            if self.device.type != "meta":
                self.store._cool_entries(self.all_entry_ids())

        run_best_effort((self.streamer.close_mailbox, self._drain_streams, _clear_state))

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.unload()
        finally:
            self._closed = True

    def _prepare_dirty_resident_blocks(
        self,
        new_plan: AdapterPlan,
        dirty_params: frozenset[str] | set[str],
    ) -> tuple[list[int], list[torch.Tensor], list[tuple[BlockSpec, BlockBuffer, list[int]]]]:
        is_meta_dev = self.device.type == "meta"
        entry_ids: list[int] = []
        bufs: list[torch.Tensor] = []
        dirty_blocks: list[tuple[BlockSpec, BlockBuffer, list[int]]] = []
        for block, buf in self._resident_buffers.values():
            dirty_idxs: list[int] = []
            for idx, w in enumerate(block.weights):
                if w.full_name not in dirty_params:
                    continue
                dirty_idxs.append(idx)
                pp = new_plan.per_param.get(w.full_name)
                if pp is not None and pp.value is not None:
                    # Release unused base/prior GPU buffers before materializing the replacement.
                    ph = _meta_tensor_for_value(pp.value.source) if is_meta_dev else placeholder_meta(w)
                    buf.raw_by_weight[idx] = ()
                    buf.base_active_tensors[idx] = None
                    buf.active_tensors[idx] = ph
                    set_targets(w.targets, ph)
                    continue
                base_active = buf.base_active_tensors[idx]
                if base_active is None:
                    # Drop the outgoing replacement tensor before lazily restoring base storage.
                    meta_ph = placeholder_meta(w)
                    buf.active_tensors[idx] = meta_ph
                    set_targets(w.targets, meta_ph)
                    raws, base_active = alloc_base_weight(w, self.device)
                    buf.raw_by_weight[idx] = raws
                    buf.base_active_tensors[idx] = base_active
                    buf.active_tensors[idx] = base_active
                elif is_meta_dev:
                    buf.active_tensors[idx] = base_active
                if is_meta_dev:
                    set_targets(w.targets, buf.active_tensors[idx])
                    continue
                for eid, raw_buf in zip(w.entry_ids, buf.raw_by_weight[idx], strict=True):
                    entry_ids.append(eid)
                    bufs.append(raw_buf)
            if dirty_idxs:
                dirty_blocks.append((block, buf, dirty_idxs))
        return entry_ids, bufs, dirty_blocks

    def _refresh_resident_adapters(
        self,
        new_plan: AdapterPlan,
        affected_params: frozenset[str] | set[str],
    ) -> None:
        dirty_params = affected_params | self._dirty_resident_params
        # Mark touched params dirty before mutating so a mid-merge error recovers cleanly.
        self._dirty_resident_params.update(dirty_params)
        with torch.inference_mode(False), device_ctx(self.device):
            entry_ids, bufs, dirty_blocks = self._prepare_dirty_resident_blocks(new_plan, dirty_params)
            if self.device.type == "meta":
                return
            stream = self._streams.compute_handle()
            self._transfer_buffers(entry_ids, bufs, stream=stream, sync=True)
            for block, buf, dirty_idxs in dirty_blocks:
                for idx in dirty_idxs:
                    w = block.weights[idx]
                    self.streamer.apply_weight_post_copy(w, idx, buf, new_plan, stream)
                    set_targets(w.targets, buf.active_tensors[idx])
            self._drain_pending_tickets()
            self._sync_compute_stream()
            cool_entry_ids = list(entry_ids) + self._resident_adapter_entry_ids_to_cool(
                new_plan,
                (block.weights[idx].full_name for block, _, dirty_idxs in dirty_blocks for idx in dirty_idxs),
                self.streamer.streamed_blocks(),
            )
            if cool_entry_ids:
                self.store._cool_entries(cool_entry_ids)

    def apply_adapter_change(
        self,
        new_plan: AdapterPlan,
        affected_params: frozenset[str] | set[str],
        *,
        loaded: bool,
    ) -> None:
        """Quiesce offloaded buffers, refresh resident weights for `new_plan`, and restore mailbox."""
        if not loaded:
            self._dirty_resident_params.clear()
            return
        closed_ok = False
        try:
            if self.streamer.has_open_mailbox:
                self.streamer.close_mailbox()
                self._drain_pending_tickets()
            elif self.streamer.is_offloaded:
                self._drain_streams(invalidate_buffers=True)
            closed_ok = True
            if self._resident_buffers:
                self._refresh_resident_adapters(new_plan, affected_params)
        finally:
            if closed_ok:
                self.streamer.restore_mailbox_if_offloaded()
        self._dirty_resident_params.clear()
