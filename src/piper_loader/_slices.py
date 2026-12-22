"""Internal GPU-indexed slice loader over `HostStore`, `HostMailbox`, and `SlotDirectory`."""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.cache import SlotDirectory, cache_plan_fetch_
from torch import nn

from ._packing import (
    allocated_device_bytes,
    require_pos_int,
    run_best_effort,
    set_targets,
    sync_if_live_cuda,
)
from ._slice_layout import (
    DEFAULT_TIER_TOLERANCE,
    SliceEntry,
    SliceLayout,
    SliceModuleSpan,
    SliceTarget,
    ValidatedSliceItem,
    build_budget_config,
    group_tiers,
    layout_grouping_key,
    make_weight_views,
    offload_vram_bytes,
    pack_dev_offsets,
    plan_tier_num_resident,
    scratch_stride_bytes,
    validate_resident_slices,
    validate_slice_module,
)
from ._slice_runtime import (
    LoadedSliceState,
    SliceStorageIds,
    WaveStreams,
    build_offload_runtime,
    plan_tier_rebalance,
)
from ._staging import (
    EntryGuard,
    current_stream_handle,
    device_ctx,
    mailbox_max_items,
    mailbox_vram_bytes,
)
from .host_store import HostStore

_DEFAULT_MAX_PROMOTE = 2
_DEFAULT_DECAY = 0.99
_DEFAULT_HYSTERESIS = 1.05

__all__ = [
    "SliceBinding",
    "SliceEntry",
    "SliceLoader",
    "build_slice_loaders",
    "plan_loader_budgets",
    "validate_resident_slices",
]


@dataclass(frozen=True)
class SliceBinding:
    loader: SliceLoader
    span: SliceModuleSpan


def _mailbox_ctrl_vram_bytes(num_offset_tables: int, max_active: int) -> int:
    num_slabs = 1 + num_offset_tables
    total = mailbox_vram_bytes(mailbox_max_items(max_active), num_slabs)
    if max_active >= 2 and max_active % 2 == 0:
        total += mailbox_vram_bytes(mailbox_max_items(max_active // 2), num_slabs)
    return total


class SliceLoader:
    """Self-contained cross-layer GPU-indexed slice loader over `HostStore` + `SlotDirectory`."""

    def __init__(
        self,
        store: HostStore,
        layout: SliceLayout,
        validated: Sequence[ValidatedSliceItem],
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
        self.num_items = len(validated)
        num_modules = require_pos_int(len(self._module_targets), "module_targets")
        self._decay = _DEFAULT_DECAY ** (1.0 / num_modules)
        eff_max_active = min(require_pos_int(max_active, "max_active"), self.num_items)
        max_mod_items = max(span.item_count for span, _ in self._module_targets)
        max_ctrl_items = max(eff_max_active, min(max_mod_items, self.num_items))
        self._item_payload_stride_bytes = tuple(it.payload_stride_bytes for it in validated)
        self._item_payload_bytes = tuple(tuple(s.nbytes for s in it.payload_sources) for it in validated)
        tiers = group_tiers(validated, tolerance=DEFAULT_TIER_TOLERANCE, resident_ids=resident_ids)
        self._fixed_entry_ids: list[int] = []
        self._payload_entry_ids: list[list[int]] = []
        self._streams: WaveStreams | None = None
        self._state: LoadedSliceState | None = None
        self._stream_lock = threading.Lock()
        self._closed = self._in_stream = False
        try:
            for item in validated:
                fixed_eid = store._register_packed_record(layout.record_stride_bytes, item.fixed_fields)
                self._fixed_entry_ids.append(fixed_eid)
                self._guard.track_entries((fixed_eid,))
                if layout.num_offset_tables:
                    pay_eids: list[int] = []
                    self._payload_entry_ids.append(pay_eids)
                    for psrc in item.payload_sources:
                        pay_eid = store._register(psrc)
                        pay_eids.append(pay_eid)
                        self._guard.track_entries((pay_eid,))
            self._budget = build_budget_config(
                self.num_items,
                layout,
                tiers,
                self._item_payload_stride_bytes,
                max_active=eff_max_active,
                max_ctrl_items=max_ctrl_items,
                mailbox_ctrl_bytes=_mailbox_ctrl_vram_bytes(layout.num_offset_tables, eff_max_active),
            )
        except BaseException:
            self._fixed_entry_ids.clear()
            self._payload_entry_ids.clear()
            self._closed = True
            raise

    def plan_tier_num_resident(self, budget: int | None) -> tuple[int, ...] | None:
        """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
        return plan_tier_num_resident(self._budget, budget)

    @property
    def full_vram_bytes(self) -> int:
        return self._budget.full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._budget.min_vram_bytes

    def vram_bytes_for(self, plan: Sequence[int] | None) -> int:
        return self._budget.full_vram_bytes if plan is None else offload_vram_bytes(self._budget, plan)

    @property
    def vram_bytes(self) -> int:
        return 0 if self._state is None else self._state.vram_bytes

    @property
    def is_offloaded(self) -> bool:
        return self._state is not None and self._state.offload is not None

    @property
    def has_active_stream(self) -> bool:
        with self._stream_lock:
            return self._in_stream

    @property
    def active_stream_label(self) -> str:
        return "stream_slices()"

    def validate_offload_device(self) -> None:
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )

    @property
    def current_tier_num_resident(self) -> tuple[int, ...] | None:
        return (
            None
            if self._state is None or self._state.offload is None
            else self._state.offload.tier_num_resident
        )

    @property
    def can_rebalance(self) -> bool:
        return (
            self.device.type == "cuda"
            and self._state is not None
            and self._state.offload is not None
            and len(self._budget.rebalanceable_tier_indices) >= 2
        )

    def plan_rebalance(self, budget: int) -> tuple[tuple[int, ...], list[int]] | None:
        st = self._state
        if st is None or st.offload is None or not self.can_rebalance:
            return None
        ewma_scores = st.offload.directory.ewma.detach().cpu().tolist()
        return plan_tier_rebalance(
            self._budget,
            st.offload.tier_num_resident,
            ewma_scores,
            self._item_payload_bytes,
            budget=budget,
        )

    def release_for_rebalance(self) -> SlotDirectory:
        st = self._state
        assert st is not None
        assert st.offload is not None
        old_dir = st.offload.directory
        self.unload(cool=False)
        return old_dir

    def _populate_slots(
        self,
        dev_slabs: Sequence[torch.Tensor],
        dev_offsets_host: Sequence[Sequence[int]],
        item_ids: Sequence[int],
        slot_indices: Sequence[int],
    ) -> None:
        if not item_ids or self.device.type == "meta" or type(dev_slabs[0]) is not torch.Tensor:
            return
        stride_bytes = self.layout.record_stride_bytes
        transfers: list[tuple[torch.Tensor, list[int], list[int]]] = [
            (
                dev_slabs[0],
                [self._fixed_entry_ids[e] for e in item_ids],
                [s * stride_bytes for s in slot_indices],
            ),
            *(
                (
                    dev_pay,
                    [self._payload_entry_ids[e][k] for e in item_ids],
                    [dev_offsets_host[k][s] for s in slot_indices],
                )
                for k, dev_pay in enumerate(dev_slabs[1:])
            ),
        ]
        cooled: list[int] = []
        try:
            for dst, entry_ids, offsets in transfers:
                if self.device.type == "cpu":
                    self.store._read_cpu_region(entry_ids, dst, offsets)
                else:
                    stream = current_stream_handle(self.device)
                    ticket = self.store._transfer_region_to_gpu(
                        entry_ids, dst, offsets, stream=stream
                    )
                    if ticket != 0:
                        self._guard.record_ticket(stream, ticket, (dst,))
                    self.store._sync_ticket(ticket, device=self.device)
                    if ticket != 0:
                        self._guard.clear_ticket(stream, ticket)
                    cooled.extend(entry_ids)
        finally:
            if cooled:
                self.store._cool_entries(cooled)

    def _alloc_slabs(
        self, num_slots: int, pay_plans: Sequence[tuple[tuple[int, ...], int]]
    ) -> tuple[
        tuple[torch.Tensor, ...],
        tuple[torch.Tensor, ...],
        tuple[tuple[int, ...], ...],
        Mapping[str, torch.Tensor],
    ]:
        dev_offsets_host = tuple(offs for offs, _ in pay_plans)
        with torch.inference_mode(False):
            # Zero-init CPU slabs so Rust `&mut [u8]` never observes uninitialized bytes
            # (including inter-field alignment gaps) when `_read_cpu_region` runs.
            alloc = torch.zeros if self.device.type == "cpu" else torch.empty
            dev_fixed = alloc(
                (num_slots, self.layout.record_stride_bytes), dtype=torch.uint8, device=self.device
            )
            dev_payloads = tuple(
                alloc((total_pay,), dtype=torch.uint8, device=self.device) for _, total_pay in pay_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs, dtype=torch.int64, device=self.device) for offs in dev_offsets_host
            )
            views = make_weight_views(
                dev_fixed, self.layout, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )
        return (dev_fixed, *dev_payloads), dev_offsets, dev_offsets_host, views

    def _load_all_vram(self) -> LoadedSliceState:
        pay_plans = [
            (tuple(offs[:-1]), offs[-1])
            for k in range(self.layout.num_offset_tables)
            for offs in (
                list(itertools.accumulate((s[k] for s in self._item_payload_stride_bytes), initial=0)),
            )
        ]
        dev_slabs, dev_offsets, dev_offsets_host, views = self._alloc_slabs(self.num_items, pay_plans)
        all_ids = range(self.num_items)
        self._populate_slots(dev_slabs, dev_offsets_host, all_ids, all_ids)
        return LoadedSliceState(
            dev_slabs,
            dev_offsets,
            dev_offsets_host,
            views,
            None,
            allocated_device_bytes((*dev_slabs, *dev_offsets)),
        )

    def _load_offloaded(
        self,
        tier_num_resident: tuple[int, ...],
        *,
        resident_items: Sequence[int] | None = None,
        prev_directory: SlotDirectory | None = None,
    ) -> LoadedSliceState:
        self.validate_offload_device()
        if self.device.type == "cuda" and self._streams is None:
            self._streams = WaveStreams.create(self.device)

        cfg = self._budget
        num_tables = self.layout.num_offset_tables
        total_res = sum(tier_num_resident)
        res_items = (
            list(resident_items)
            if resident_items is not None
            else [
                e
                for t, nr in zip(cfg.tiers, tier_num_resident, strict=True)
                for e in t.item_ids[:nr]
            ]
        )
        scr_strides = scratch_stride_bytes(cfg.tiers, tier_num_resident, num_tables)
        pay_plans = [
            pack_dev_offsets(
                cfg.tiers,
                tier_num_resident,
                k,
                item_payload_stride_bytes=self._item_payload_stride_bytes,
                tail_count=cfg.max_active,
                tail_stride_bytes=scr_strides[k],
            )
            for k in range(num_tables)
        ]
        item_tier: list[int] | None = None
        if cfg.has_item_tier:
            item_tier = [-1] * self.num_items
            for t_idx, (tier, nr) in enumerate(zip(cfg.tiers, tier_num_resident, strict=True)):
                if not tier.always_resident and nr < tier.count:
                    for e in tier.item_ids:
                        item_tier[e] = t_idx

        dev_slabs, dev_offsets, dev_offsets_host, views = self._alloc_slabs(
            total_res + cfg.max_active, pay_plans
        )
        with torch.inference_mode(False):
            directory = SlotDirectory.empty(
                num_items=self.num_items,
                num_resident=total_res,
                num_scratch=cfg.max_active,
                policy="ewma",
                device=self.device,
                initial_resident_items=res_items,
                tier_resident_counts=tier_num_resident if len(cfg.tiers) > 1 else None,
                item_tier=item_tier,
            )
            if prev_directory is not None:
                directory.copy_scores_from_(prev_directory)
        self._populate_slots(dev_slabs, dev_offsets_host, res_items, range(total_res))
        storage_ids = SliceStorageIds(
            self._fixed_entry_ids, self._payload_entry_ids, self._item_payload_bytes
        )
        rt = build_offload_runtime(
            self.store,
            self.device,
            self._guard,
            cfg,
            storage_ids,
            tier_num_resident,
            scr_strides,
            directory,
            dev_slabs,
            dev_offsets,
        )
        try:
            sync_if_live_cuda(self.device, dev_slabs[0])
            vram = (
                allocated_device_bytes(
                    (
                        *dev_slabs,
                        *dev_offsets,
                        *(t for t in rt.item_bytes_gpu if t is not None),
                        rt.fetch_items_gpu,
                        rt.dst_slots_gpu,
                        rt.num_ops_gpu,
                        *rt.wave_maps,
                        *directory.directory_tensors(),
                        directory.item_tier,
                    )
                )
                + rt.compute_mb.vram_bytes
                + (0 if rt.copy_mb is None else rt.copy_mb.vram_bytes)
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                rt.close()
            raise
        return LoadedSliceState(dev_slabs, dev_offsets, dev_offsets_host, views, rt, vram)

    def _install_views(self) -> None:
        with torch.inference_mode(False):
            for span, rel_targets in self._module_targets:
                views = self.views_for(span)
                for rel_name, targets, _, _ in rel_targets:
                    set_targets(targets, views[rel_name])

    def _restore_meta(self) -> None:
        with torch.inference_mode(False):
            for _, rel_targets in self._module_targets:
                for _, targets, shape, dtype in rel_targets:
                    set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))

    def load(
        self,
        tier_num_resident: tuple[int, ...] | None,
        *,
        resident_items: Sequence[int] | None = None,
        prev_directory: SlotDirectory | None = None,
    ) -> None:
        self.unload(cool=prev_directory is None)
        self._state = (
            self._load_all_vram()
            if tier_num_resident is None
            else self._load_offloaded(
                tier_num_resident,
                resident_items=resident_items,
                prev_directory=prev_directory,
            )
        )
        try:
            self._install_views()
        except BaseException:
            with contextlib.suppress(BaseException):
                self.unload()
            raise

    def all_entry_ids(self) -> list[int]:
        return list(self._fixed_entry_ids) + [eid for row in self._payload_entry_ids for eid in row]

    def _sync_cuda_streams(self) -> None:
        if self.device.type == "cuda":
            with device_ctx(self.device):
                torch.cuda.current_stream(self.device).synchronize()
                if self._streams is not None:
                    self._streams.copy_stream.synchronize()

    def drain(self) -> None:
        st = self._state
        if self._closed or st is None:
            return
        steps: list[Callable[[], None]] = []
        if st.offload is not None:
            steps.append(st.offload.drain)
        if self.device.type == "cuda":
            steps.append(self._sync_cuda_streams)
        if steps:
            run_best_effort(steps)

    def unload(self, *, cool: bool = True) -> None:
        st = self._state
        if st is None:
            return

        def _reset_state() -> None:
            self._state = None
            self._restore_meta()
            if cool and not self._closed and self.device.type != "meta":
                self.store._cool_entries(self.all_entry_ids())

        steps: list[Callable[[], object]] = [self._sync_cuda_streams, _reset_state]
        if st.offload is not None:
            steps.insert(0, st.offload.close)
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

    def views_for(self, span: SliceModuleSpan) -> Mapping[str, torch.Tensor]:
        """Return zero-copy views for a module (`[span.item_count, ...]` all-VRAM; `[total_slots, ...]` offloaded)."""
        st = self._state
        assert st is not None
        if st.offload is not None:
            base = st.views
        else:
            lo, hi = span.item_offset, span.item_offset + span.item_count
            base = (
                st.views
                if lo == 0 and hi == self.num_items
                else make_weight_views(
                    st.dev_slabs[0][lo:hi],
                    self.layout,
                    payload_arenas=st.dev_slabs[1:],
                    slot_offsets=tuple(off[lo:hi] for off in st.dev_offsets),
                )
            )
        if not span.aliases:
            return base
        return MappingProxyType({**base, **{alias: base[canon] for alias, canon in span.aliases}})

    def stream_slices(
        self, span: SliceModuleSpan, ids: torch.Tensor, *, promote: bool = True
    ) -> Iterator[tuple[Mapping[str, torch.Tensor], torch.Tensor, torch.Tensor | None, bool]]:
        st = self._state
        assert st is not None
        with self._stream_lock:
            if self._in_stream:
                raise RuntimeError("Cannot nest stream_slices() on the same offload_slices loader.")
            self._in_stream = True
        try:
            views = self.views_for(span)
            if st.offload is None:
                yield views, ids, None, False
                return
            rt = st.offload
            if ids.numel() <= self._budget.max_active:
                plan = cache_plan_fetch_(
                    ids,
                    rt.directory,
                    item_offset=span.item_offset,
                    item_count=span.item_count,
                    promote=promote,
                    max_promote=_DEFAULT_MAX_PROMOTE,
                    decay=self._decay,
                    hysteresis=_DEFAULT_HYSTERESIS,
                    out_fetch_items=rt.fetch_items_gpu,
                    out_dst_slots=rt.dst_slots_gpu,
                    out_num_ops=rt.num_ops_gpu,
                )
                assert plan.slot_ids is not None
                max_misses = min(int(ids.numel()), span.offloadable_count)
                if max_misses > 0:
                    rt.stage_slices(rt.compute_mb, rt.compute_tag, plan, 0, max_misses, 0)
                yield views, plan.slot_ids, None, False
                return
            yield from rt.stream_waves(self.store, self._streams, span, views, ids, decay=self._decay)
        finally:
            with self._stream_lock:
                self._in_stream = False


def build_slice_loaders(
    store: HostStore,
    device: torch.device,
    expanded_slices: Sequence[tuple[nn.Module, str]],
    slice_entries: Sequence[Sequence[SliceEntry]],
    *,
    max_active: int,
    resident_slices: tuple[int, ...],
    guard: EntryGuard,
) -> tuple[list[SliceLoader], dict[int, SliceBinding], set[str]]:
    """Validate, unbind, group by layout, and construct `SliceLoader`s + module bindings."""
    if not expanded_slices:
        return [], {}, set()
    param_names: set[str] = set()
    grouped: dict[
        tuple[object, ...],
        tuple[
            SliceLayout,
            list[tuple[nn.Module, list[ValidatedSliceItem], tuple[SliceTarget, ...], tuple[tuple[str, str], ...]]],
        ],
    ] = {}
    for (sl_mod, sl_path), entries in zip(expanded_slices, slice_entries, strict=True):
        layout, mod_validated, rel_targets, aliases = validate_slice_module(
            sl_path, entries, resident_slices, param_names
        )
        grouped.setdefault(layout_grouping_key(layout), (layout, []))[1].append(
            (sl_mod, mod_validated, rel_targets, aliases)
        )

    loaders: list[SliceLoader] = []
    bindings: dict[int, SliceBinding] = {}
    try:
        for group_layout, mod_group in grouped.values():
            loader_validated: list[ValidatedSliceItem] = []
            loader_resident_ids: list[int] = []
            mod_records: list[tuple[nn.Module, SliceModuleSpan, tuple[SliceTarget, ...]]] = []
            for sl_mod, mod_validated, mod_rel_targets, aliases in mod_group:
                offset, count = len(loader_validated), len(mod_validated)
                loader_validated.extend(mod_validated)
                loader_resident_ids.extend(offset + p for p in resident_slices)
                span = SliceModuleSpan(offset, count, count - len(resident_slices), aliases)
                mod_records.append((sl_mod, span, mod_rel_targets))
            loader = SliceLoader(
                store,
                group_layout,
                loader_validated,
                device=device,
                max_active=max_active,
                resident_ids=loader_resident_ids,
                guard=guard,
                module_targets=[(span, rel_targets) for _, span, rel_targets in mod_records],
            )
            loaders.append(loader)
            for sl_mod, span, _ in mod_records:
                bindings[id(sl_mod)] = SliceBinding(loader, span)
    except BaseException:
        for loader in loaders:
            with contextlib.suppress(BaseException):
                loader.close()
        raise
    return loaders, bindings, param_names


def plan_loader_budgets(
    loaders: Sequence[SliceLoader], total_budget: int
) -> list[tuple[int, ...] | None]:
    """Distribute `total_budget` proportionally across slice loaders and return per-loader resident plans."""
    if not loaders:
        return []
    alloc = [ld.min_vram_bytes for ld in loaders]
    surplus = max(0, total_budget - sum(alloc))
    while surplus > 0:
        headrooms = [max(0, ld.full_vram_bytes - b) for ld, b in zip(loaders, alloc, strict=True)]
        total_hr = sum(headrooms)
        if total_hr == 0:
            break
        given = 0
        for i, hr in enumerate(headrooms):
            if hr > 0:
                add = min(hr, (surplus * hr) // total_hr)
                alloc[i] += add
                given += add
        if given == 0:
            for i, hr in enumerate(headrooms):
                if hr > 0 and surplus > 0:
                    add = min(hr, surplus)
                    alloc[i] += add
                    surplus -= add
            break
        surplus -= given
    return [ld.plan_tier_num_resident(b) for ld, b in zip(loaders, alloc, strict=True)]
