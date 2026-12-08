"""Architecture guardrails: public API golden snapshot and module import DAG."""

from __future__ import annotations

import ast
import difflib
import inspect
import os
import types
import typing
from pathlib import Path

import piper_loader

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "src" / "piper_loader"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "public_api_snapshot.txt"

# Explicit acyclic layering for `src/piper_loader/*.py`.
# Sibling top-level subsystems (model_loader, weight_cache, page_cache, indexed, collectives)
# must never cross-import each other; lower layers must never import upward.
ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "checkpoint": frozenset({"_core"}),
    "host_store": frozenset({"_core", "checkpoint"}),
    "_packing": frozenset({"checkpoint"}),
    "quantized": frozenset({"checkpoint", "host_store"}),
    "adapters": frozenset({"checkpoint", "host_store", "quantized"}),
    "model_loader": frozenset({"adapters", "checkpoint", "host_store", "quantized"}),
    "weight_cache": frozenset({"_packing", "host_store"}),
    "page_cache": frozenset({"_packing", "host_store"}),
    "indexed": frozenset({"_core", "checkpoint", "host_store"}),
    "collectives": frozenset({"_core", "host_store"}),
    "__init__": frozenset(
        {
            "_core",
            "_packing",
            "adapters",
            "checkpoint",
            "collectives",
            "host_store",
            "indexed",
            "model_loader",
            "page_cache",
            "weight_cache",
        }
    ),
}

PUBLIC_DUNDERS = frozenset(
    {"__init__", "__enter__", "__exit__", "__len__", "__contains__", "__getitem__", "__iter__"}
)
FORBIDDEN_PRIVATE_PREFIXES = ("piper_kernels", "torch")


def _format_annotation(ann: object) -> str:
    if isinstance(ann, str):
        res = ann
    elif ann is type(None):
        res = "None"
    elif isinstance(ann, types.UnionType):
        res = " | ".join(_format_annotation(a) for a in typing.get_args(ann))
    elif (origin := typing.get_origin(ann)) is typing.Literal:
        args = ", ".join(repr(a) for a in typing.get_args(ann))
        res = f"Literal[{args}]"
    elif origin is not None:
        args = ", ".join(_format_annotation(a) for a in typing.get_args(ann))
        res = f"{_format_annotation(origin)}[{args}]"
    elif isinstance(ann, type):
        res = f"torch.{ann.__qualname__}" if ann.__module__ == "torch" else ann.__qualname__
    else:
        res = repr(ann)
    return res


def _format_signature(obj: object) -> str:
    try:
        sig = inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "(...)"
    parts: list[str] = []
    pos_only = False
    kw_only = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_only = True
        elif pos_only:
            parts.append("/")
            pos_only = False
        if param.kind == inspect.Parameter.KEYWORD_ONLY and not kw_only:
            parts.append("*")
            kw_only = True
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            kw_only = True

        prefix = "*" if param.kind == inspect.Parameter.VAR_POSITIONAL else (
            "**" if param.kind == inspect.Parameter.VAR_KEYWORD else ""
        )
        chunk = f"{prefix}{param.name}"
        if param.annotation is not inspect.Parameter.empty:
            chunk += f": {_format_annotation(param.annotation)}"
        if param.default is not inspect.Parameter.empty:
            chunk += f" = {param.default!r}"
        parts.append(chunk)
    if pos_only:
        parts.append("/")
    ret = ""
    if sig.return_annotation is not inspect.Signature.empty:
        ret = f" -> {_format_annotation(sig.return_annotation)}"
    return f"({', '.join(parts)}){ret}"


def _render_class(name: str, cls: type) -> list[str]:
    bases = [b.__name__ for b in cls.__bases__ if b is not object]
    base_str = f"({', '.join(bases)})" if bases else ""
    out = [f"class {name}{base_str}:"]
    annotations = {k: v for k, v in inspect.get_annotations(cls).items() if not k.startswith("_")}
    members: list[str] = [f"  field {k}: {_format_annotation(v)}" for k, v in annotations.items()]

    for mname, raw in cls.__dict__.items():
        if mname.startswith("_") and mname not in PUBLIC_DUNDERS:
            continue
        if mname == "__init__" and getattr(raw, "__module__", None) == "typing":
            continue
        if isinstance(raw, property):
            ret = ""
            if raw.fget is not None:
                sig = inspect.signature(raw.fget)
                if sig.return_annotation is not inspect.Signature.empty:
                    ret = f" -> {_format_annotation(sig.return_annotation)}"
            rw = "property(rw)" if raw.fset is not None else "property"
            members.append(f"  {rw} {mname}{ret}")
        elif isinstance(raw, (staticmethod, classmethod)):
            members.append(f"  {type(raw).__name__} {mname}{_format_signature(raw.__func__)}")
        elif inspect.isfunction(raw) or inspect.ismethoddescriptor(raw) or inspect.isbuiltin(raw):
            members.append(f"  def {mname}{_format_signature(raw)}")
        elif isinstance(raw, types.MemberDescriptorType) and mname in annotations:
            continue
        elif not callable(raw):
            members.append(f"  attr {mname}: {type(raw).__name__}")

    out.extend(sorted(set(members)))
    return out


def _render_public_api() -> str:
    lines: list[str] = []
    for name in sorted(piper_loader.__all__):
        obj = getattr(piper_loader, name)
        if inspect.isclass(obj):
            lines.extend(_render_class(name, obj))
        elif inspect.isfunction(obj):
            lines.append(f"def {name}{_format_signature(obj)}")
        elif isinstance(obj, types.UnionType) or typing.get_origin(obj) is not None:
            lines.append(f"type {name} = {_format_annotation(obj)}")
        else:
            lines.append(f"const {name} = {obj!r}")
    return "\n".join(lines) + "\n"


def test_public_api_matches_snapshot() -> None:
    exported = list(piper_loader.__all__)
    assert len(exported) == len(set(exported)), "duplicate entries in piper_loader.__all__"

    actual = _render_public_api()
    if os.environ.get("UPDATE_API_SNAPSHOT") == "1":
        SNAPSHOT_PATH.write_text(actual, encoding="utf-8", newline="\n")

    assert SNAPSHOT_PATH.exists(), (
        f"Missing {SNAPSHOT_PATH}. Generate with: "
        "UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_architecture.py"
    )
    expected = SNAPSHOT_PATH.read_text(encoding="utf-8")
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="tests/public_api_snapshot.txt",
                tofile="current piper_loader.__all__",
            )
        )
        raise AssertionError(
            "Public API snapshot drift detected! Review the diff carefully; if intentional,\n"
            "regenerate with: UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_architecture.py\n\n"
            f"{diff}"
        )


def _assert_dag(graph: dict[str, frozenset[str]]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> None:
        if node in visited:
            return
        assert node not in visiting, f"cycle detected in ALLOWED_INTERNAL_IMPORTS involving {node!r}"
        visiting.add(node)
        for dep in graph.get(node, frozenset()):
            dfs(dep)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        dfs(node)


def _check_external_import(mod_name: str, imported_mod: str, names: list[str], violations: list[str]) -> None:
    parts = imported_mod.split(".")
    if parts[0] not in FORBIDDEN_PRIVATE_PREFIXES:
        return
    if any(seg.startswith("_") for seg in parts[1:]):
        violations.append(f"{mod_name}: private external module import {imported_mod!r}")
    for sym in names:
        if sym.startswith("_"):
            violations.append(f"{mod_name}: private symbol {sym!r} imported from {imported_mod!r}")


def _check_internal_targets(
    mod: str, targets: list[str], allowed: frozenset[str], violations: list[str]
) -> None:
    for target in targets:
        if target not in allowed:
            violations.append(f"{mod}: disallowed internal import {target!r}")


def _check_module_imports(path: Path, allowed: frozenset[str], violations: list[str]) -> None:
    mod = path.stem
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names]
            if node.level > 0:
                targets = [node.module.split(".")[0]] if node.module else names
                _check_internal_targets(mod, targets, allowed, violations)
            elif node.module and (node.module == "piper_loader" or node.module.startswith("piper_loader.")):
                parts = node.module.split(".")
                targets = [parts[1]] if len(parts) > 1 else names
                _check_internal_targets(mod, targets, allowed, violations)
            elif node.module:
                _check_external_import(mod, node.module, names, violations)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "piper_loader" or alias.name.startswith("piper_loader."):
                    parts = alias.name.split(".")
                    target = parts[1] if len(parts) > 1 else "__init__"
                    _check_internal_targets(mod, [target], allowed, violations)
                else:
                    _check_external_import(mod, alias.name, [], violations)


def test_module_import_dag_and_boundaries() -> None:
    _assert_dag(ALLOWED_INTERNAL_IMPORTS)

    py_files = sorted(PKG_DIR.glob("*.py"))
    discovered = {p.stem for p in py_files}
    assert discovered == set(ALLOWED_INTERNAL_IMPORTS), (
        f"Module list changed; update ALLOWED_INTERNAL_IMPORTS in {__file__}: "
        f"added={sorted(discovered - set(ALLOWED_INTERNAL_IMPORTS))}, "
        f"removed={sorted(set(ALLOWED_INTERNAL_IMPORTS) - discovered)}"
    )

    violations: list[str] = []
    for path in py_files:
        _check_module_imports(path, ALLOWED_INTERNAL_IMPORTS[path.stem], violations)

    assert not violations, "Architecture boundary violations:\n" + "\n".join(violations)
