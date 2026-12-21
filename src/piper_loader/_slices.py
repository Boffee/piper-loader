"""Internal GPU-indexed slice pool over `HostStore`, `HostMailbox`, and `SlotDirectory`."""

from __future__ import annotations

import contextlib
import itertools
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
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
    make_weight_views,
    offload_vram_bytes,
    pack_dev_offsets,
    plan_tier_res_counts,
    schema_grouping_key,
    scratch_strides,
    validate_resident_slices,
    validate_slice_module,
)
from ._slice_runtime import (
    LoadedSliceState,
    SliceStorageIds,
    WaveStreams,
    build_offload_runtime,
)
from ._staging import (
    EntryGuard,
    current_stream_handle,
    device_ctx,
    mailbox_max_items,
    mailbox_vram_bytes,
    unregister_wids,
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
    "install_slice_views",
    "plan_loader_budgets",
    "restore_slice_meta",
    "validate_resident_slices",
]


@dataclass
class SliceBinding:
    pool: SliceLoader
    span: SliceModuleSpan
    rel_targets: tuple[SliceTarget, ...]


def _mailbox_ctrl_vram_bytes(num_offset_tables: int, max_active: int) -> int:
    n_slabs = 1 + num_offset_tables
    total = mailbox_vram_bytes(mailbox_max_items(max_active), n_slabs)
    if max_active >= 2 and max_active % 2 == 0:
        total += mailbox_vram_bytes(mailbox_max_items(max_active // 2), n_slabs)
    return total


class SliceLoader:
    """Self-contained cross-layer GPU-indexed slice pool over `HostStore` + `SlotDirectory`."""

    def __init__(
        self,
        store: HostStore,
        schema: SliceLayout,
        validated: Sequence[ValidatedSliceItem],
        *,
        device: torch.device,
        max_active: int,
        num_modules: int,
        guard: EntryGuard,
        pinned_ids: Sequence[int] = (),
        max_module_items: int | None = None,
        tier_tolerance: float = DEFAULT_TIER_TOLERANCE,
    ) -> None:
        self.store, self.device, self.schema = store, device, schema
        self._guard = guard
        self.num_items = len(validated)
        self._decay = _DEFAULT_DECAY ** (1.0 / require_pos_int(num_modules, "num_modules"))
        eff_max_active = min(require_pos_int(max_active, "max_active"), self.num_items)
        max_ctrl_items = max(
            eff_max_active,
            self.num_items if max_module_items is None else min(max_module_items, self.num_items),
        )
        self._item_payload_strides = tuple(it.payload_strides for it in validated)
        self._item_payload_nbytes = tuple(tuple(s.nbytes for s in it.payload_sources) for it in validated)
        tiers = group_tiers(validated, tolerance=tier_tolerance, pinned_ids=pinned_ids)
        self._fixed_wids: list[int] = []
        self._payload_wids: list[list[int]] = []
        self._streams: WaveStreams | None = None
        self._state: LoadedSliceState | None = None
        self._stream_lock = threading.Lock()
        self._closed = self._in_stream = False
        try:
            for item in validated:
                fwid = store._register_packed_record(schema.record_stride, item.fixed_fields)
                self._fixed_wids.append(fwid)
                self._guard.track_wids((fwid,))
                if schema.num_offset_tables:
                    pwids: list[int] = []
                    self._payload_wids.append(pwids)
                    for psrc in item.payload_sources:
                        pwid = store._register(psrc)
                        pwids.append(pwid)
                        self._guard.track_wids((pwid,))
            self._budget = build_budget_config(
                self.num_items,
                schema,
                tiers,
                self._item_payload_strides,
                max_active=eff_max_active,
                max_ctrl_items=max_ctrl_items,
                mailbox_ctrl_bytes=_mailbox_ctrl_vram_bytes(schema.num_offset_tables, eff_max_active),
            )
        except BaseException:
            with contextlib.suppress(BaseException):
                self._unregister_all()
            self._closed = True
            raise

    def plan_res_counts(self, budget: int | None) -> tuple[int, ...] | None:
        """Return per-tier resident counts for `budget`, or `None` when all-VRAM fits."""
        return plan_tier_res_counts(self._budget, budget)

    @property
    def full_vram_bytes(self) -> int:
        return self._budget.full_vram_bytes

    @property
    def min_vram_bytes(self) -> int:
        return self._budget.min_vram_bytes

    def vram_for(self, plan: Sequence[int] | None) -> int:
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

    def validate_offload_device(self) -> None:
        if self.device.type not in ("cuda", "meta"):
            raise ValueError(
                f"Offloaded offload_slices requires a CUDA/ROCm GPU or meta device; got {self.device}."
            )

    @property
    def current_res_counts(self) -> tuple[int, ...] | None:
        return None if self._state is None or self._state.offload is None else self._state.offload.res_counts

    def _populate_slots(
        self,
        dev_slabs: Sequence[torch.Tensor],
        dev_offsets_host: Sequence[Sequence[int]],
        item_ids: Sequence[int],
        slot_indices: Sequence[int],
    ) -> None:
        if not item_ids or self.device.type == "meta" or type(dev_slabs[0]) is not torch.Tensor:
            return
        stride = self.schema.record_stride
        transfers: list[tuple[torch.Tensor, list[int], list[int]]] = [
            (dev_slabs[0], [self._fixed_wids[e] for e in item_ids], [s * stride for s in slot_indices]),
            *(
                (
                    dev_pay,
                    [self._payload_wids[e][k] for e in item_ids],
                    [dev_offsets_host[k][s] for s in slot_indices],
                )
                for k, dev_pay in enumerate(dev_slabs[1:])
            ),
        ]
        cooled: list[int] = []
        try:
            for dst, wids, offsets in transfers:
                if self.device.type == "cpu":
                    self.store._read_cpu_region(wids, dst, offsets)
                else:
                    stream = current_stream_handle(self.device)
                    ticket = self.store._transfer_region_to_gpu(
                        wids, dst, offsets, stream=stream
                    )
                    if ticket != 0:
                        self._guard.record_ticket(stream, ticket, (dst,))
                    self.store._sync_ticket(ticket, device=self.device)
                    if ticket != 0:
                        self._guard.clear_ticket(stream, ticket)
                    cooled.extend(wids)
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
            dev_fixed = alloc((num_slots, self.schema.record_stride), dtype=torch.uint8, device=self.device)
            dev_payloads = tuple(
                alloc((total_pay,), dtype=torch.uint8, device=self.device) for _, total_pay in pay_plans
            )
            dev_offsets = tuple(
                torch.tensor(offs, dtype=torch.int64, device=self.device) for offs in dev_offsets_host
            )
            views = make_weight_views(
                dev_fixed, self.schema, payload_arenas=dev_payloads, slot_offsets=dev_offsets
            )
        return (dev_fixed, *dev_payloads), dev_offsets, dev_offsets_host, views

    def _load_all_vram(self) -> LoadedSliceState:
        pay_plans = [
            (tuple(offs[:-1]), offs[-1])
            for k in range(self.schema.num_offset_tables)
            for offs in (list(itertools.accumulate((s[k] for s in self._item_payload_strides), initial=0)),)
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

    def _load_offloaded(self, res_counts: tuple[int, ...]) -> LoadedSliceState:
        self.validate_offload_device()
        if self.device.type == "cuda" and self._streams is None:
            self._streams = WaveStreams.create(self.device)

        cfg = self._budget
        num_tables = self.schema.num_offset_tables
        total_res = sum(res_counts)
        res_items = [e for t, rc in zip(cfg.tiers, res_counts, strict=True) for e in t.item_ids[:rc]]
        scr_strides = scratch_strides(cfg.tiers, res_counts, num_tables)
        pay_plans = [
            pack_dev_offsets(
                cfg.tiers,
                res_counts,
                k,
                item_payload_strides=self._item_payload_strides,
                tail_count=cfg.max_active,
                tail_stride=scr_strides[k],
            )
            for k in range(num_tables)
        ]
        item_tier: list[int] | None = None
        if cfg.has_item_tier:
            item_tier = [-1] * self.num_items
            for t_idx, (tier, rc) in enumerate(zip(cfg.tiers, res_counts, strict=True)):
                if not tier.pinned and rc < tier.count:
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
                tier_resident_counts=res_counts if len(cfg.tiers) > 1 else None,
                item_tier=item_tier,
            )
        self._populate_slots(dev_slabs, dev_offsets_host, res_items, range(total_res))
        storage_ids = SliceStorageIds(self._fixed_wids, self._payload_wids, self._item_payload_nbytes)
        rt = build_offload_runtime(
            self.store,
            self.device,
            self._guard,
            cfg,
            storage_ids,
            res_counts,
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

    def load(self, res_counts: tuple[int, ...] | None) -> None:
        self.unload()
        self._state = (
            self._load_all_vram()
            if res_counts is None
            else self._load_offloaded(res_counts)
        )

    def all_weight_ids(self) -> list[int]:
        return list(self._fixed_wids) + [w for row in self._payload_wids for w in row]

    def sync_streams(self) -> None:
        if self._streams is not None:
            with device_ctx(self.device):
                self._streams.copy_stream.synchronize()

    def unload(self) -> None:
        st = self._state
        if st is not None and st.offload is not None:
            st.offload.close()
        self._state = None
        if not self._closed and self.device.type != "meta":
            self.store._cool_entries(self.all_weight_ids())

    def close(self) -> None:
        steps = [self.unload]
        if not self._closed:
            self._closed = True
            steps.append(self._unregister_all)
        run_best_effort(steps)

    def _unregister_all(self) -> None:
        wids = list(self._fixed_wids) + [w for row in self._payload_wids for w in row]
        self._fixed_wids.clear()
        self._payload_wids.clear()
        unregister_wids(self.store, wids, guard=self._guard)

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
                    self.schema,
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
                raise RuntimeError("Cannot nest stream_slices() on the same offload_slices pool.")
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
    """Validate, unbind, group by schema, and construct `SliceLoader`s + module bindings."""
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
        schema, mod_validated, rel_targets, aliases = validate_slice_module(
            sl_path, entries, resident_slices, param_names
        )
        grouped.setdefault(schema_grouping_key(schema), (schema, []))[1].append(
            (sl_mod, mod_validated, rel_targets, aliases)
        )

    pools: list[SliceLoader] = []
    bindings: dict[int, SliceBinding] = {}
    try:
        for group_schema, mod_group in grouped.values():
            pool_validated: list[ValidatedSliceItem] = []
            pool_pinned: list[int] = []
            mod_records: list[tuple[nn.Module, SliceModuleSpan, tuple[SliceTarget, ...]]] = []
            max_mod_items = 0
            for sl_mod, mod_validated, mod_rel_targets, aliases in mod_group:
                offset, count = len(pool_validated), len(mod_validated)
                max_mod_items = max(max_mod_items, count)
                pool_validated.extend(mod_validated)
                pool_pinned.extend(offset + p for p in resident_slices)
                span = SliceModuleSpan(offset, count, count - len(resident_slices), aliases)
                mod_records.append((sl_mod, span, mod_rel_targets))
            pool = SliceLoader(
                store,
                group_schema,
                pool_validated,
                device=device,
                max_active=max_active,
                pinned_ids=pool_pinned,
                max_module_items=max_mod_items,
                num_modules=len(mod_group),
                guard=guard,
            )
            pools.append(pool)
            for sl_mod, span, mod_rel_targets in mod_records:
                bindings[id(sl_mod)] = SliceBinding(pool, span, mod_rel_targets)
    except BaseException:
        for pool in pools:
            with contextlib.suppress(BaseException):
                pool.close()
        raise
    return pools, bindings, param_names


def install_slice_views(
    bindings: Iterable[SliceBinding], pool_ids: set[int]
) -> None:
    """Install loaded slice views onto every module belonging to `pool_ids`."""
    with torch.inference_mode(False):
        for binding in bindings:
            if id(binding.pool) not in pool_ids:
                continue
            views = binding.pool.views_for(binding.span)
            for rel_name, targets, _, _ in binding.rel_targets:
                set_targets(targets, views[rel_name])


def restore_slice_meta(
    bindings: Iterable[SliceBinding], pool_ids: set[int] | None = None
) -> None:
    """Restore zero-VRAM `meta` placeholders for slice bindings matching `pool_ids`."""
    with torch.inference_mode(False):
        for binding in bindings:
            if pool_ids is not None and id(binding.pool) not in pool_ids:
                continue
            for _, targets, shape, dtype in binding.rel_targets:
                set_targets(targets, torch.empty(shape, dtype=dtype, device="meta"))


def plan_loader_budgets(pools: Sequence[SliceLoader], total_budget: int) -> list[tuple[int, ...] | None]:
    """Distribute `total_budget` proportionally across slice pools and return per-pool resident plans."""
    if not pools:
        return []
    alloc = [p.min_vram_bytes for p in pools]
    surplus = max(0, total_budget - sum(alloc))
    while surplus > 0:
        headrooms = [max(0, p.full_vram_bytes - b) for p, b in zip(pools, alloc, strict=True)]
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
    return [p.plan_res_counts(b) for p, b in zip(pools, alloc, strict=True)]
