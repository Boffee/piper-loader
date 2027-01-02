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
from ._packing import ParameterTarget, run_best_effort
from ._slice_layout import BoundSliceWeight
from ._slice_rebalance import plan_loader_budgets
from ._slices import SliceBinding, SliceLoader, build_slice_loaders
from ._tables import TableLoader
from .checkpoint import CheckpointValue, FileTensor, QuantizedWeightSpec, SafetensorsIndex
from .host_store import HostStore

WeightMapping = Mapping[str, CheckpointValue | None] | SafetensorsIndex
_OwnerKey = tuple[str, int]  # ("resident", 0) | ("block", index) | ("slice", index) | ("table", index)


@dataclass(frozen=True)
class OffloadConfig:
    """Normalized offload topology and sizing options for `bind_model`."""

    offload_blocks: Sequence[nn.Module]
    offload_slices: Sequence[nn.Module]
    offload_tables: Sequence[nn.Module]
    max_active_slices: int
    resident_slices: tuple[int, ...]
    max_table_cache_bytes: int


@dataclass(frozen=True)
class BoundModel:
    """Immutable bound topology and engines constructed once by `bind_model`."""

    blocks: BlockLoader
    slice_loaders: tuple[SliceLoader, ...]
    slices_by_module_id: Mapping[int, SliceBinding]
    slice_modules: frozenset[int]
    slice_parameter_names: frozenset[str]
    table_loader: TableLoader | None
    table_parameter_names: frozenset[str]
    known_model_modules: frozenset[int]
    known_parameters: frozenset[str]
    parameter_aliases: Mapping[str, str]


def _iter_unwrapped_modules(root: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    seen: set[int] = set()
    for raw_path, module in root.named_modules():
        if isinstance(getattr(module, "_orig_mod", None), nn.Module) or id(module) in seen:
            continue
        seen.add(id(module))
        path = ".".join(s for s in raw_path.split(".") if s != "_orig_mod") if "_orig_mod" in raw_path else raw_path
        yield path, module


def _expand_module_groups(
    entries: Sequence[nn.Module], module_to_path: Mapping[int, str], *, label: str
) -> tuple[list[tuple[nn.Module, str]], dict[int, int]]:
    expanded: list[tuple[nn.Module, str]] = []
    owner_map: dict[int, int] = {}
    seen_roots: set[int] = set()
    for entry in entries:
        raw = unwrap_module(entry)
        if id(raw) not in module_to_path:
            raise ValueError(f"{label} entry {type(raw).__name__} is not a registered submodule of model.")
        if id(raw) in seen_roots:
            raise ValueError(f"Duplicate {label} entry for submodule {module_to_path[id(raw)]!r}.")
        seen_roots.add(id(raw))
        for child in raw if isinstance(raw, nn.ModuleList) else (raw,):
            block = unwrap_module(child)
            block_path = module_to_path.get(id(block))
            if block_path is None:
                raise ValueError(f"{label} block {type(block).__name__} is not a registered submodule of model.")
            block_index = len(expanded)
            for _, submodule in _iter_unwrapped_modules(block):
                if (previous := owner_map.get(id(submodule))) is not None:
                    raise ValueError(
                        f"Overlapping {label} subtrees: {block_path!r} overlaps with {expanded[previous][1]!r}."
                    )
                owner_map[id(submodule)] = block_index
            expanded.append((block, block_path))
    return expanded, owner_map


def _is_equivalent_source(first: CheckpointValue | None, second: CheckpointValue | None) -> bool:
    if first is second:
        return True
    if isinstance(first, FileTensor) and isinstance(second, FileTensor):
        return (
            first._get_identity_key() == second._get_identity_key()
            and first.shape == second.shape
            and first.dtype == second.dtype
        )
    if isinstance(first, QuantizedWeightSpec) and isinstance(second, QuantizedWeightSpec):
        return (
            first.weight_type is second.weight_type
            and first.active_type is second.active_type
            and dict(first.metadata) == dict(second.metadata)
            and set(first.storage) == set(second.storage)
            and all(_is_equivalent_source(first.storage[k], second.storage[k]) for k in first.storage)
        )
    if isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor) and type(first) is type(second):
        if isinstance(first, QuantizedWeight) and isinstance(second, QuantizedWeight):
            first_storage, first_meta = first.as_storage()
            second_storage, second_meta = second.as_storage()
            return (
                dict(first_meta) == dict(second_meta)
                and set(first_storage) == set(second_storage)
                and all(_is_equivalent_source(first_storage[k], second_storage[k]) for k in first_storage)
            )
        return (
            first.device == second.device
            and first.device.type != "meta"
            and first.dtype == second.dtype
            and tuple(first.shape) == tuple(second.shape)
            and tuple(first.stride()) == tuple(second.stride())
            and (first.numel() == 0 or int(first.data_ptr()) == int(second.data_ptr()))
        )
    return False


def _collect_tied_targets(
    primary: tuple[nn.Module, str, bool, str, _OwnerKey],
    siblings: Sequence[tuple[nn.Module, str, bool, str, _OwnerKey]],
    source: CheckpointValue | None,
    weights: WeightMapping,
    consumed: set[tuple[int, str, bool]],
    aliases: dict[str, str],
) -> tuple[ParameterTarget, ...]:
    module, leaf, is_param, full_name, owner = primary
    primary_key = (id(module), leaf, is_param)
    targets: list[ParameterTarget] = [(module, leaf, is_param)]
    for sib_mod, sib_leaf, sib_is_param, sib_name, sib_owner in siblings:
        sib_key = (id(sib_mod), sib_leaf, sib_is_param)
        if sib_key == primary_key:
            continue
        if sib_owner != owner:
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {sib_name!r} cannot cross an offload boundary."
            )
        if sib_name in weights and not _is_equivalent_source(source, weights[sib_name]):
            raise ValueError(
                f"Tied parameter/buffer {full_name!r} and {sib_name!r} received distinct weight sources; "
                "untie them on the model before binding if distinct weights are intended."
            )
        targets.append((sib_mod, sib_leaf, sib_is_param))
        consumed.add(sib_key)
        aliases[sib_name] = full_name
    return tuple(targets)


def _collect_model_attributes(
    named_modules: Sequence[tuple[str, nn.Module]],
    owner_map: Mapping[int, int],
    slice_owner_map: Mapping[int, int],
    table_owner_map: Mapping[int, int],
) -> tuple[
    list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]],
    dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]],
]:
    attributes: list[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]] = []
    by_tensor_id: dict[int, list[tuple[nn.Module, str, bool, str, _OwnerKey]]] = {}
    for module_path, module in named_modules:
        mid = id(module)
        if (idx := table_owner_map.get(mid)) is not None:
            owner: _OwnerKey = ("table", idx)
        elif (idx := slice_owner_map.get(mid)) is not None:
            owner = ("slice", idx)
        elif (idx := owner_map.get(mid)) is not None:
            owner = ("block", idx)
        else:
            owner = ("resident", 0)
        for is_param, pairs in (
            (True, module.named_parameters(recurse=False, remove_duplicate=False)),
            (False, module.named_buffers(recurse=False, remove_duplicate=False)),
        ):
            for leaf, tensor in pairs:
                full_name = f"{module_path}.{leaf}" if module_path else leaf
                attributes.append((module, leaf, is_param, full_name, owner, tensor))
                by_tensor_id.setdefault(id(tensor), []).append((module, leaf, is_param, full_name, owner))
    return attributes, by_tensor_id


def _validate_offload_overlaps(
    expanded: Sequence[tuple[nn.Module, str]],
    expanded_slices: Sequence[tuple[nn.Module, str]],
    slice_owner_map: Mapping[int, int],
    expanded_tables: Sequence[tuple[nn.Module, str]],
    table_owner_map: Mapping[int, int],
) -> None:
    for block, path in expanded:
        if (ti := table_owner_map.get(id(block))) is not None:
            raise ValueError(
                f"Offload block {path!r} cannot be contained in offload_tables entry {expanded_tables[ti][1]!r}."
            )
        if (si := slice_owner_map.get(id(block))) is not None:
            raise ValueError(
                f"Offload block {path!r} cannot be contained in offload_slices entry {expanded_slices[si][1]!r}."
            )
    for mod, path in expanded_slices:
        if (ti := table_owner_map.get(id(mod))) is not None:
            raise ValueError(
                f"offload_slices entry {path!r} overlaps with offload_tables entry {expanded_tables[ti][1]!r}."
            )
    for mod, path in expanded_tables:
        if (si := slice_owner_map.get(id(mod))) is not None:
            raise ValueError(
                f"offload_tables entry {path!r} overlaps with offload_slices entry {expanded_slices[si][1]!r}."
            )


def _bind_tables(
    store: HostStore,
    device: torch.device,
    expanded_tables: Sequence[tuple[nn.Module, str]],
    table_specs_input: Sequence[
        Sequence[tuple[str, tuple[ParameterTarget, ...], torch.Tensor, CheckpointValue | None]]
    ],
    *,
    max_table_cache_bytes: int,
    guard: EntryGuard,
) -> tuple[TableLoader | None, frozenset[str]]:
    if not expanded_tables:
        return None, frozenset()
    validated: list[
        tuple[nn.Module, str, tuple[ParameterTarget, ...], torch.Tensor, FileTensor | QuantizedWeightSpec]
    ] = []
    for (table_module, table_path), entries in zip(expanded_tables, table_specs_input, strict=True):
        if len(entries) != 1:
            raise ValueError(
                f"offload_tables module {table_path!r} must have exactly 1 bound weight in weights; "
                f"found {len(entries)}."
            )
        full_name, targets, tensor, source = entries[0]
        if not isinstance(source, (FileTensor, QuantizedWeightSpec)):
            raise ValueError(
                f"offload_tables module {table_path!r} weight {full_name!r} must be a "
                f"disk-backed FileTensor or QuantizedWeightSpec; got {type(source).__name__}."
            )
        validated.append((table_module, full_name, targets, tensor, source))

    loader = TableLoader(
        store, device, validated, max_table_cache_bytes=max_table_cache_bytes, direct_io=store._direct_io, guard=guard
    )
    return loader, loader.parameter_names


def _partition_bound_weights(
    attributes: Sequence[tuple[nn.Module, str, bool, str, _OwnerKey, torch.Tensor]],
    by_tensor_id: Mapping[int, Sequence[tuple[nn.Module, str, bool, str, _OwnerKey]]],
    weights: WeightMapping,
    module_to_path: Mapping[int, str],
    expanded: Sequence[tuple[nn.Module, str]],
    expanded_slices: Sequence[tuple[nn.Module, str]],
    expanded_tables: Sequence[tuple[nn.Module, str]],
    *,
    store: HostStore,
    guard: EntryGuard,
) -> tuple[
    list[BoundWeight],
    list[list[BoundWeight]],
    list[list[BoundSliceWeight]],
    list[list[tuple[str, tuple[ParameterTarget, ...], torch.Tensor, CheckpointValue | None]]],
    set[str],
    dict[str, str],
]:
    resident_weights: list[BoundWeight] = []
    block_weights: list[list[BoundWeight]] = [[] for _ in expanded]
    slice_weights: list[list[BoundSliceWeight]] = [[] for _ in expanded_slices]
    table_entries: list[list[tuple[str, tuple[ParameterTarget, ...], torch.Tensor, CheckpointValue | None]]] = [
        [] for _ in expanded_tables
    ]
    consumed: set[tuple[int, str, bool]] = set()
    known_parameters: set[str] = set()
    parameter_aliases: dict[str, str] = {}

    for module, leaf, is_param, full_name, owner, tensor in attributes:
        if (id(module), leaf, is_param) in consumed or full_name not in weights:
            continue
        source = weights[full_name]
        targets = _collect_tied_targets(
            (module, leaf, is_param, full_name, owner),
            by_tensor_id[id(tensor)],
            source,
            weights,
            consumed,
            parameter_aliases,
        )
        kind, index = owner
        if kind == "table":
            table_entries[index].append((full_name, targets, tensor, source))
            continue
        if kind == "slice":
            prefix = expanded_slices[index][1] + "." if expanded_slices[index][1] else ""
            alias_names = tuple(
                (f"{module_to_path[id(m)]}.{l_name}" if module_to_path[id(m)] else l_name).removeprefix(prefix)
                for m, l_name, _ in targets[1:]
            )
            slice_weights[index].append(
                BoundSliceWeight(full_name, full_name.removeprefix(prefix), alias_names, targets, tensor, source)
            )
            continue
        known_parameters.add(full_name)
        prefix = "" if kind == "resident" else expanded[index][1] + "."
        bound = bind_weight(
            store,
            full_name=full_name,
            relative_name=full_name.removeprefix(prefix),
            targets=targets,
            current_tensor=tensor,
            source=source,
        )
        if bound.owned_memory_entry_ids:
            guard.track_entries(bound.owned_memory_entry_ids)
        (resident_weights if kind == "resident" else block_weights[index]).append(bound)

    return resident_weights, block_weights, slice_weights, table_entries, known_parameters, parameter_aliases


def bind_model(
    model: nn.Module,
    weights: WeightMapping,
    config: OffloadConfig,
    *,
    store: HostStore,
    device: torch.device,
    num_block_buffers: int,
    guard: EntryGuard,
) -> BoundModel:
    """Walk `model` once, validate offload partitions/ties, and construct immutable bound engines."""
    slice_loaders: list[SliceLoader] = []
    table_loader: TableLoader | None = None
    try:
        raw_model = unwrap_module(model)
        named_modules = list(_iter_unwrapped_modules(raw_model))
        module_to_path = {id(m): p for p, m in named_modules}
        expanded, owner_map = _expand_module_groups(config.offload_blocks, module_to_path, label="offload_blocks")
        expanded_slices, slice_owner_map = _expand_module_groups(
            config.offload_slices, module_to_path, label="offload_slices"
        )
        expanded_tables, table_owner_map = _expand_module_groups(
            config.offload_tables, module_to_path, label="offload_tables"
        )
        if config.resident_slices and not expanded_slices:
            raise ValueError("resident_slices requires offload_slices to be non-empty.")
        if config.max_table_cache_bytes and not expanded_tables:
            raise ValueError("max_table_cache_bytes requires offload_tables to be non-empty.")
        _validate_offload_overlaps(expanded, expanded_slices, slice_owner_map, expanded_tables, table_owner_map)

        attributes, by_tensor_id = _collect_model_attributes(
            named_modules, owner_map, slice_owner_map, table_owner_map
        )
        resident_weights, block_weights, slice_weights, table_entries, known_parameters, parameter_aliases = (
            _partition_bound_weights(
                attributes, by_tensor_id, weights, module_to_path, expanded, expanded_slices, expanded_tables,
                store=store, guard=guard,
            )
        )
        slice_loaders, slices_by_module_id, slice_parameter_names = build_slice_loaders(
            store, device, expanded_slices, slice_weights,
            max_active=config.max_active_slices, resident_slices=config.resident_slices, guard=guard,
        )
        known_model_modules = frozenset(module_to_path)
        table_loader, table_parameter_names = _bind_tables(
            store, device, expanded_tables, table_entries,
            max_table_cache_bytes=config.max_table_cache_bytes, guard=guard,
        )
        blocks = BlockLoader(
            store,
            device,
            root_model=raw_model,
            resident_weights=resident_weights,
            offload_blocks=[(b, wl) for (b, _), wl in zip(expanded, block_weights, strict=True)],
            known_model_modules=known_model_modules,
            num_block_buffers=num_block_buffers,
            guard=guard,
        )
        return BoundModel(
            blocks=blocks,
            slice_loaders=tuple(slice_loaders),
            slices_by_module_id=MappingProxyType(slices_by_module_id),
            slice_modules=frozenset(slice_owner_map),
            slice_parameter_names=frozenset(slice_parameter_names),
            table_loader=table_loader,
            table_parameter_names=table_parameter_names,
            known_model_modules=known_model_modules,
            known_parameters=frozenset(known_parameters),
            parameter_aliases=MappingProxyType(parameter_aliases),
        )
    except BaseException:
        steps = [loader.close for loader in slice_loaders]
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
) -> tuple[int, list[tuple[int, ...] | None]]:
    tables_vram = 0 if table_loader is None else table_loader.min_vram_bytes
    full_bytes = blocks.full_vram_bytes + sum(sl.full_vram_bytes for sl in slice_loaders) + tables_vram
    if max_vram_bytes is None or max_vram_bytes >= full_bytes:
        return blocks.num_offload_blocks, [None] * len(slice_loaders)
    slices_min = sum(sl.min_vram_bytes for sl in slice_loaders)
    min_bytes = blocks.min_vram_bytes + slices_min + tables_vram
    if max_vram_bytes < min_bytes:
        raise ValueError(
            f"max_vram_bytes ({max_vram_bytes}) is below minimum required ({min_bytes}) for "
            f"resident weights, offload_slices, offload_tables, and num_block_buffers={num_block_buffers}."
        )
    num_resident_blocks = blocks.plan_num_resident(max_vram_bytes - slices_min - tables_vram)
    remaining_after_blocks = max_vram_bytes - blocks.compute_vram_bytes(num_resident_blocks) - tables_vram
    slice_plans = plan_loader_budgets([sl.budget for sl in slice_loaders], remaining_after_blocks)
    for loader, plan in zip(slice_loaders, slice_plans, strict=True):
        if plan is not None:
            loader.validate_offload_device()
            break
    return num_resident_blocks, slice_plans


def plan_rebalance_loaders(
    blocks: BlockLoader,
    slice_loaders: Sequence[SliceLoader],
    table_loader: TableLoader | None,
    max_vram_bytes: int,
) -> list[tuple[SliceLoader, tuple[int, ...], list[int]]]:
    """Compute per-pool mixed-bitrate rebalance plans sharing available VRAM slack."""
    blocks_used = blocks.compute_vram_bytes(blocks.num_resident_blocks)
    tables_used = 0 if table_loader is None else table_loader.min_vram_bytes
    total_slice_budget = max_vram_bytes - blocks_used - tables_used
    current_used = [sl.compute_vram_bytes(sl.current_tier_num_resident) for sl in slice_loaders]
    reserved = [max(used, sl.min_vram_bytes) for used, sl in zip(current_used, slice_loaders, strict=True)]
    if sum(reserved) > total_slice_budget:
        reserved = list(current_used)
    slack = max(0, total_slice_budget - sum(reserved))

    plans: list[tuple[SliceLoader, tuple[int, ...], list[int]]] = []
    for loader, reservation in zip(slice_loaders, reserved, strict=True):
        if not loader.can_rebalance:
            continue
        planned = loader.plan_rebalance(min(reservation + slack, loader.full_vram_bytes - 1))
        if planned is None:
            continue
        new_resident, resident_slices = planned
        new_reservation = max(loader.compute_vram_bytes(new_resident), loader.min_vram_bytes)
        slack = max(0, slack - (new_reservation - reservation))
        plans.append((loader, new_resident, resident_slices))
    return plans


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
        selected = raw[:1] if first_only else raw
        output: list[nn.Module] = []
        for index, target in enumerate(selected):
            if isinstance(target, nn.ModuleList) or not isinstance(target, nn.Module):
                pos = "first item" if first_only else f"item {index}"
                raise TypeError(f"{label} {pos} must be an nn.Module (not nn.ModuleList); got {type(target).__name__}.")
            output.append(target)
        return tuple(output)
    allowed = (
        "an nn.Module, nn.ModuleList, or Sequence[nn.Module]"
        if allow_module_list
        else "an nn.Module or Sequence[nn.Module]"
    )
    raise TypeError(f"{label} requires {allowed} (got {type(raw).__name__}); one-shot iterators are not allowed.")


def collect_module_slice_views(
    module: nn.Module, *, ids_device: torch.device, slice_modules: frozenset[int] = frozenset()
) -> Mapping[str, torch.Tensor]:
    raw = unwrap_module(module)
    submodules = list(_iter_unwrapped_modules(raw))
    if slice_modules and any(id(sub) in slice_modules for _, sub in submodules):
        raise ValueError(
            f"Module {type(raw).__name__} overlaps with an offload_slices entry; "
            "pass the registered offload_slices module directly to stream_slices()."
        )
    views: dict[str, torch.Tensor] = {}
    for module_path, submodule in submodules:
        for pairs in (
            submodule.named_parameters(recurse=False, remove_duplicate=False),
            submodule.named_buffers(recurse=False, remove_duplicate=False),
        ):
            for leaf, tensor in pairs:
                relative = f"{module_path}.{leaf}" if module_path else leaf
                if ids_device.type != "meta" and tensor.device.type == "meta":
                    raise RuntimeError(
                        f"Cannot stream slices from meta weight {relative!r} with {ids_device} "
                        "ids; stage the owning block or load weights onto a concrete device."
                    )
                views[relative] = tensor
    return MappingProxyType(views)
