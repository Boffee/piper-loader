"""Internal model-walking, offload binding, VRAM budget planning, and module-target helpers."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from piper_kernels.weights import QuantizedWeight
from torch import nn

from ._blocks import BlockLoader, BoundWeight, EntryGuard, bind_weight, unwrap_module
from ._packing import ParamTarget, run_best_effort
from ._slices import (
    SliceBinding,
    SliceEntry,
    SliceLoader,
    build_slice_loaders,
    plan_loader_budgets,
)
from ._tables import TableLoader
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec, SafetensorsIndex

WeightMapping = Mapping[str, CheckpointValue | None] | SafetensorsIndex
_OwnerKey = tuple[str, int]  # ("res", 0) | ("blk", idx) | ("slice", idx) | ("tbl", idx)


@dataclass(frozen=True)
class OffloadConfig:
    """Normalized offload topology and sizing options for `bind_model`."""

    offload_blocks: Sequence[nn.Module]
    offload_slices: Sequence[nn.Module]
    offload_tables: Sequence[nn.Module]
    max_active_slices: int
    resident_slices: tuple[int, ...]
    max_table_cache_bytes: int


@dataclass
class BoundModel:
    """Resolved offload loaders and bound parameter metadata returned by `bind_model`."""

    slice_loaders: list[SliceLoader]
    slices_by_mod_id: dict[int, SliceBinding]
    slice_param_names: set[str]
    table_loader: TableLoader | None
    table_param_names: set[str]
    known_model_mods: frozenset[int]
    known_params: set[str]
    param_aliases: dict[str, str]


def _iter_unwrapped_modules(root: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    seen: set[int] = set()
    for raw_path, mod in root.named_modules():
        if isinstance(getattr(mod, "_orig_mod", None), nn.Module) or id(mod) in seen:
            continue
        seen.add(id(mod))
        path = (
            ".".join(seg for seg in raw_path.split(".") if seg != "_orig_mod")
            if "_orig_mod" in raw_path
            else raw_path
        )
        yield path, mod


def _expand_module_groups(
    entries: Sequence[nn.Module],
    mod_to_path: Mapping[int, str],
    *,
    label: str,
) -> tuple[list[tuple[nn.Module, str]], dict[int, int]]:
    expanded: list[tuple[nn.Module, str]] = []
    owner_map: dict[int, int] = {}
    seen_roots: set[int] = set()
    for entry in entries:
        raw = unwrap_module(entry)
        if id(raw) not in mod_to_path:
            raise ValueError(
                f"{label} entry {type(raw).__name__} is not a registered submodule of model."
            )
        if id(raw) in seen_roots:
            raise ValueError(
                f"Duplicate {label} entry for submodule {mod_to_path[id(raw)]!r}."
            )
        seen_roots.add(id(raw))
        for child in raw if isinstance(raw, nn.ModuleList) else (raw,):
            blk = unwrap_module(child)
            blk_path = mod_to_path.get(id(blk))
            if blk_path is None:
                raise ValueError(
                    f"{label} block {type(blk).__name__} is not a registered submodule of model."
                )
            blk_idx = len(expanded)
            for _, sub in _iter_unwrapped_modules(blk):
                if (prev := owner_map.get(id(sub))) is not None:
                    raise ValueError(
                        f"Overlapping {label} subtrees: {blk_path!r} overlaps with "
                        f"{expanded[prev][1]!r}."
                    )
                owner_map[id(sub)] = blk_idx
            expanded.append((blk, blk_path))
    return expanded, owner_map


def _sources_equivalent(a: CheckpointValue | None, b: CheckpointValue | None) -> bool:
    if a is b:
        return True
    if isinstance(a, FileTensor) and isinstance(b, FileTensor):
        return (
            a._identity_key() == b._identity_key()
            and a.shape == b.shape
            and a.dtype == b.dtype
        )
    if isinstance(a, QuantizedWeightSpec) and isinstance(b, QuantizedWeightSpec):
        return (
            a.weight_type is b.weight_type
            and a.active_type is b.active_type
            and dict(a.metadata) == dict(b.metadata)
            and set(a.storage) == set(b.storage)
            and all(_sources_equivalent(a.storage[k], b.storage[k]) for k in a.storage)
        )
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and type(a) is type(b):
        if isinstance(a, QuantizedWeight) and isinstance(b, QuantizedWeight):
            sa, ma = a.as_storage()
            sb, mb = b.as_storage()
            return (
                dict(ma) == dict(mb)
                and set(sa) == set(sb)
                and all(_sources_equivalent(sa[k], sb[k]) for k in sa)
            )
        return (
            a.device == b.device
            and a.device.type != "meta"
            and a.dtype == b.dtype
            and tuple(a.shape) == tuple(b.shape)
            and tuple(a.stride()) == tuple(b.stride())
            and (a.numel() == 0 or int(a.data_ptr()) == int(b.data_ptr()))
        )
    return False


def _collect_tied_targets(
    primary: tuple[nn.Module, str, bool, str, _OwnerKey],
    siblings: Sequence[tuple[nn.Module, str, bool, str, _OwnerKey]],
    src: CheckpointValue | None,
    weights: WeightMapping,
    consumed: set[tuple[int, str, bool]],
    aliases: dict[str, str],
) -> tuple[ParamTarget, ...]:
    mod, leaf, is_param, full_name, owner = primary
    ref_key = (id(mod), leaf, is_param)
    targets: list[ParamTarget] = [(mod, leaf, is_param)]
    for s_mod, s_leaf, s_param, s_name, s_owner in siblings:
        sib_key = (id(s_mod), s_leaf, s_param)
        if sib_key == ref_key:
            continue
        if s_owner != owner:
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {s_name!r} "
                "cannot cross an offload boundary."
            )
        if s_name in weights and not _sources_equivalent(src, weights[s_name]):
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {s_name!r} received distinct "
                "weight sources; untie them on the model before binding if distinct "
                "weights are intended."
            )
        targets.append((s_mod, s_leaf, s_param))
        consumed.add(sib_key)
        aliases[s_name] = full_name
    return tuple(targets)


def _collect_model_attrs(
    named_mods: Sequence[tuple[str, nn.Module]],
    owner_map: Mapping[int, int],
    slice_owner_map: Mapping[int, int],
    table_owner_map: Mapping[int, int],
) -> tuple[
    list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]],
    dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]],
]:
    attrs: list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]] = []
    by_tid: dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]] = {}
    for mod_path, mod in named_mods:
        mid = id(mod)
        if (tbl_idx := table_owner_map.get(mid)) is not None:
            owner: _OwnerKey = ("tbl", tbl_idx)
        elif (sl_idx := slice_owner_map.get(mid)) is not None:
            owner = ("slice", sl_idx)
        elif (blk_idx := owner_map.get(mid)) is not None:
            owner = ("blk", blk_idx)
        else:
            owner = ("res", 0)
        for is_param, pairs in (
            (True, mod.named_parameters(recurse=False, remove_duplicate=False)),
            (False, mod.named_buffers(recurse=False, remove_duplicate=False)),
        ):
            for leaf, tensor in pairs:
                full_name = f"{mod_path}.{leaf}" if mod_path else leaf
                attrs.append((mod, leaf, is_param, full_name, owner, tensor))
                by_tid.setdefault(id(tensor), []).append((mod, leaf, is_param, full_name, owner))
    return attrs, by_tid


def _validate_offload_overlaps(
    expanded: Sequence[tuple[nn.Module, str]],
    expanded_slices: Sequence[tuple[nn.Module, str]],
    slice_owner_map: Mapping[int, int],
    expanded_tables: Sequence[tuple[nn.Module, str]],
    table_owner_map: Mapping[int, int],
) -> None:
    for blk, blk_path in expanded:
        if (tbl_idx := table_owner_map.get(id(blk))) is not None:
            raise ValueError(
                f"Offload block {blk_path!r} cannot be contained in offload_tables entry "
                f"{expanded_tables[tbl_idx][1]!r}."
            )
        if (sl_idx := slice_owner_map.get(id(blk))) is not None:
            raise ValueError(
                f"Offload block {blk_path!r} cannot be contained in offload_slices entry "
                f"{expanded_slices[sl_idx][1]!r}."
            )
    for sl_mod, sl_path in expanded_slices:
        if (tbl_idx := table_owner_map.get(id(sl_mod))) is not None:
            raise ValueError(
                f"offload_slices entry {sl_path!r} overlaps with offload_tables entry "
                f"{expanded_tables[tbl_idx][1]!r}."
            )
    for tbl_mod, tbl_path in expanded_tables:
        if (sl_idx := slice_owner_map.get(id(tbl_mod))) is not None:
            raise ValueError(
                f"offload_tables entry {tbl_path!r} overlaps with offload_slices entry "
                f"{expanded_slices[sl_idx][1]!r}."
            )


def _bind_tables(
    blocks: BlockLoader,
    expanded_tables: Sequence[tuple[nn.Module, str]],
    table_entries: Sequence[
        Sequence[tuple[str, tuple[ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
    ],
    *,
    max_table_cache_bytes: int,
    guard: EntryGuard,
) -> tuple[TableLoader | None, set[str]]:
    if not expanded_tables:
        return None, set()
    validated: list[
        tuple[nn.Module, str, tuple[ParamTarget, ...], torch.Tensor, FileTensor | QuantizedWeightSpec]
    ] = []
    for (tbl_mod, tbl_path), entries in zip(expanded_tables, table_entries, strict=True):
        if len(entries) != 1:
            raise ValueError(
                f"offload_tables module {tbl_path!r} must have exactly 1 bound weight in "
                f"weights; found {len(entries)}."
            )
        full_name, targets, tensor, src = entries[0]
        if not isinstance(src, (FileTensor, QuantizedWeightSpec)):
            raise ValueError(
                f"offload_tables module {tbl_path!r} weight {full_name!r} must be a "
                f"disk-backed FileTensor or QuantizedWeightSpec; got {type(src).__name__}."
            )
        validated.append((tbl_mod, full_name, targets, tensor, src))

    loader = TableLoader(
        blocks.store,
        blocks.device,
        validated,
        max_table_cache_bytes=max_table_cache_bytes,
        direct_io=blocks.store._direct_io,
        guard=guard,
    )
    return loader, set(loader.param_names)


def _partition_bound_weights(
    attrs: Sequence[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]],
    by_tid: Mapping[int, Sequence[tuple[nn.Module, str, bool, str, _OwnerKey]]],
    weights: WeightMapping,
    mod_to_path: Mapping[int, str],
    expanded: Sequence[tuple[nn.Module, str]],
    expanded_slices: Sequence[tuple[nn.Module, str]],
    expanded_tables: Sequence[tuple[nn.Module, str]],
    *,
    blocks: BlockLoader,
    guard: EntryGuard,
) -> tuple[
    list[BoundWeight],
    list[list[BoundWeight]],
    list[list[SliceEntry]],
    list[list[tuple[str, tuple[ParamTarget, ...], torch.Tensor, CheckpointValue | None]]],
    set[str],
    dict[str, str],
]:
    resident_weights: list[BoundWeight] = []
    block_weights: list[list[BoundWeight]] = [[] for _ in expanded]
    slice_entries: list[list[SliceEntry]] = [[] for _ in expanded_slices]
    table_entries: list[
        list[tuple[str, tuple[ParamTarget, ...], torch.Tensor, CheckpointValue | None]]
    ] = [[] for _ in expanded_tables]
    consumed: set[tuple[int, str, bool]] = set()
    known_params: set[str] = set()
    param_aliases: dict[str, str] = {}

    for mod, leaf, is_param, full_name, owner, tensor in attrs:
        if (id(mod), leaf, is_param) in consumed or full_name not in weights:
            continue
        src = weights[full_name]
        targets = _collect_tied_targets(
            (mod, leaf, is_param, full_name, owner),
            by_tid[id(tensor)],
            src,
            weights,
            consumed,
            param_aliases,
        )
        kind, idx = owner
        if kind == "tbl":
            table_entries[idx].append((full_name, targets, tensor, src))
            continue
        if kind == "slice":
            prefix = expanded_slices[idx][1] + "." if expanded_slices[idx][1] else ""
            alias_rels = tuple(
                (f"{mod_to_path[id(t_mod)]}.{t_leaf}" if mod_to_path[id(t_mod)] else t_leaf).removeprefix(prefix)
                for t_mod, t_leaf, _ in targets[1:]
            )
            slice_entries[idx].append(
                (full_name, full_name.removeprefix(prefix), alias_rels, targets, tensor, src)
            )
            continue
        known_params.add(full_name)
        prefix = "" if kind == "res" else expanded[idx][1] + "."
        bound = bind_weight(
            blocks.store,
            full_name=full_name,
            rel_name=full_name.removeprefix(prefix),
            targets=targets,
            cur_tensor=tensor,
            src=src,
        )
        if bound.owned_mem_entry_ids:
            guard.track_entries(bound.owned_mem_entry_ids)
        (resident_weights if kind == "res" else block_weights[idx]).append(bound)

    return resident_weights, block_weights, slice_entries, table_entries, known_params, param_aliases


def bind_model(
    model: nn.Module,
    weights: WeightMapping,
    config: OffloadConfig,
    *,
    blocks: BlockLoader,
    guard: EntryGuard,
) -> BoundModel:
    """Walk `model` once, validate offload partitions/ties, and construct slice/table/block bindings."""
    slice_loaders: list[SliceLoader] = []
    table_loader: TableLoader | None = None
    try:
        raw_model = unwrap_module(model)
        named_mods = list(_iter_unwrapped_modules(raw_model))
        mod_to_path = {id(mod): path for path, mod in named_mods}
        expanded, owner_map = _expand_module_groups(
            config.offload_blocks, mod_to_path, label="offload_blocks"
        )
        expanded_slices, slice_owner_map = _expand_module_groups(
            config.offload_slices, mod_to_path, label="offload_slices"
        )
        expanded_tables, table_owner_map = _expand_module_groups(
            config.offload_tables, mod_to_path, label="offload_tables"
        )
        if config.resident_slices and not expanded_slices:
            raise ValueError("resident_slices requires offload_slices to be non-empty.")
        if config.max_table_cache_bytes and not expanded_tables:
            raise ValueError("max_table_cache_bytes requires offload_tables to be non-empty.")
        _validate_offload_overlaps(
            expanded, expanded_slices, slice_owner_map, expanded_tables, table_owner_map
        )

        attrs, by_tid = _collect_model_attrs(
            named_mods, owner_map, slice_owner_map, table_owner_map
        )
        (
            resident_weights,
            block_weights,
            slice_entries,
            table_entries,
            known_params,
            param_aliases,
        ) = _partition_bound_weights(
            attrs,
            by_tid,
            weights,
            mod_to_path,
            expanded,
            expanded_slices,
            expanded_tables,
            blocks=blocks,
            guard=guard,
        )

        slice_loaders, slices_by_mod_id, slice_param_names = build_slice_loaders(
            blocks.store,
            blocks.device,
            expanded_slices,
            slice_entries,
            max_active=config.max_active_slices,
            resident_slices=config.resident_slices,
            guard=guard,
        )
        known_model_mods = frozenset(mod_to_path)
        table_loader, table_param_names = _bind_tables(
            blocks,
            expanded_tables,
            table_entries,
            max_table_cache_bytes=config.max_table_cache_bytes,
            guard=guard,
        )
        blocks.configure_blocks(
            raw_model,
            resident_weights,
            [(blk, wlist) for (blk, _), wlist in zip(expanded, block_weights, strict=True)],
            known_model_mods=known_model_mods,
        )
        return BoundModel(
            slice_loaders=slice_loaders,
            slices_by_mod_id=slices_by_mod_id,
            slice_param_names=slice_param_names,
            table_loader=table_loader,
            table_param_names=table_param_names,
            known_model_mods=known_model_mods,
            known_params=known_params,
            param_aliases=param_aliases,
        )
    except BaseException:
        steps = [p.close for p in slice_loaders]
        if table_loader is not None:
            steps.append(table_loader.close)
        steps.append(guard.unregister_all)
        with contextlib.suppress(BaseException):
            run_best_effort(steps)
        raise


def plan_vram_budget(
    blocks: BlockLoader,
    slice_loaders: Sequence[SliceLoader],
    table_loader: TableLoader | None,
    max_vram_bytes: int | None,
    *,
    num_block_buffers: int,
) -> tuple[int, list[tuple[int, ...] | None], int]:
    all_tables = 0 if table_loader is None else table_loader.num_tables
    full_bytes = (
        blocks.full_vram_bytes
        + sum(ld.full_vram_bytes for ld in slice_loaders)
        + (0 if table_loader is None else table_loader.full_vram_bytes)
    )
    if max_vram_bytes is None or max_vram_bytes >= full_bytes:
        return blocks.num_offload_blocks, [None] * len(slice_loaders), all_tables
    slices_min = sum(ld.min_vram_bytes for ld in slice_loaders)
    tables_min = 0 if table_loader is None else table_loader.min_vram_bytes
    min_bytes = blocks.min_vram_bytes + slices_min + tables_min
    if max_vram_bytes < min_bytes:
        raise ValueError(
            f"max_vram_bytes ({max_vram_bytes}) is below minimum required ({min_bytes}) for "
            f"resident weights, offload_slices, offload_tables, and "
            f"num_block_buffers={num_block_buffers}."
        )
    num_res_blocks = blocks.plan_num_resident(max_vram_bytes - slices_min - tables_min)
    rem_after_blocks = max_vram_bytes - blocks.vram_bytes_for(num_res_blocks) - tables_min
    slice_plans = plan_loader_budgets(slice_loaders, rem_after_blocks)
    for loader, plan in zip(slice_loaders, slice_plans, strict=True):
        if plan is not None:
            loader.validate_offload_device()
            break
    slice_used = sum(
        ld.vram_bytes_for(plan) for ld, plan in zip(slice_loaders, slice_plans, strict=True)
    )
    num_res_tables = (
        0
        if table_loader is None
        else table_loader.plan_num_resident(
            max_vram_bytes - blocks.vram_bytes_for(num_res_blocks) - slice_used
        )
    )
    return num_res_blocks, slice_plans, num_res_tables


def normalize_module_targets(
    raw: nn.Module | nn.ModuleList | Sequence[nn.Module] | None,
    *,
    label: str,
    allow_module_list: bool,
    first_only: bool = False,
) -> tuple[nn.Module, ...]:
    if raw is None:
        return ()
    if isinstance(raw, nn.ModuleList):
        if not allow_module_list:
            raise TypeError(
                f"{label} does not accept nn.ModuleList directly; pass a "
                "list/tuple of modules (e.g. [blocks[0], other]) or use stream_blocks(..., prefetch=blocks)."
            )
        return (raw[0],) if len(raw) > 0 else ()
    if isinstance(raw, nn.Module):
        return (raw,)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = raw[:1] if first_only else raw
        out: list[nn.Module] = []
        for idx, item in enumerate(items):
            if isinstance(item, nn.ModuleList) or not isinstance(item, nn.Module):
                pos = "first item" if first_only else f"item {idx}"
                raise TypeError(
                    f"{label} {pos} must be an nn.Module (not nn.ModuleList); "
                    f"got {type(item).__name__}."
                )
            out.append(item)
        return tuple(out)
    allowed = (
        "an nn.Module, nn.ModuleList, or Sequence[nn.Module]"
        if allow_module_list
        else "an nn.Module or Sequence[nn.Module]"
    )
    raise TypeError(f"{label} requires {allowed} (got {type(raw).__name__}); one-shot iterators are not allowed.")


def module_slice_views(module: nn.Module) -> Mapping[str, torch.Tensor]:
    raw = unwrap_module(module)
    views: dict[str, torch.Tensor] = {}
    for mod_path, sub in _iter_unwrapped_modules(raw):
        for pairs in (
            sub.named_parameters(recurse=False, remove_duplicate=False),
            sub.named_buffers(recurse=False, remove_duplicate=False),
        ):
            for leaf, tensor in pairs:
                rel = f"{mod_path}.{leaf}" if mod_path else leaf
                views[rel] = tensor
    return MappingProxyType(views)
