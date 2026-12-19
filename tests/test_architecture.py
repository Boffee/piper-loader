"""Architecture guardrails: public API golden snapshot and module import DAG."""

from __future__ import annotations

import ast
import difflib
import inspect
import os
import re
import types
import typing
from pathlib import Path

import pytest

import piper_loader

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "src" / "piper_loader"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "public_api_snapshot.txt"

# Explicit acyclic layering for `src/piper_loader/*.py`.
# Lower layers (`_packing`, `checkpoint`, `weight_store`, `_quantized`, `adapters`,
# `_blocks`, `_slices`, `_tables`) must never import upward; sibling top-level
# subsystems (`model_loader`, `state_cache`, `collectives`) must never cross-import each other.
ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "_packing": frozenset(),
    "checkpoint": frozenset({"_core", "_packing"}),
    "weight_store": frozenset({"_core", "checkpoint"}),
    "_slices": frozenset({"_core", "_packing", "checkpoint", "weight_store"}),
    "_quantized": frozenset({"checkpoint", "weight_store"}),
    "_tables": frozenset({"_core", "_packing", "_quantized", "checkpoint", "weight_store"}),
    "adapters": frozenset({"_packing", "_quantized", "checkpoint", "weight_store"}),
    "_blocks": frozenset({"_core", "_packing", "_quantized", "adapters", "checkpoint", "weight_store"}),
    "model_loader": frozenset(
        {
            "_blocks",
            "_packing",
            "_slices",
            "_tables",
            "adapters",
            "checkpoint",
            "weight_store",
        }
    ),
    "state_cache": frozenset({"_packing", "weight_store"}),
    "collectives": frozenset({"_core", "weight_store"}),
    "__init__": frozenset(
        {
            "_core",
            "adapters",
            "checkpoint",
            "collectives",
            "model_loader",
            "state_cache",
            "weight_store",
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
    elif isinstance(ann, typing.TypeAliasType):
        res = ann.__name__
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


def _format_type_param(tp: object) -> str:
    if isinstance(tp, typing.TypeVar):
        out = tp.__name__
        if tp.__bound__ is not None:
            out += f": {_format_annotation(tp.__bound__)}"
        if tp.has_default():
            out += f" = {_format_annotation(tp.__default__)}"
        return out
    return repr(tp)


def _render_class(name: str, cls: type) -> list[str]:
    type_params = getattr(cls, "__type_params__", ())
    tp_str = (
        f"[{', '.join(_format_type_param(tp) for tp in type_params)}]" if type_params else ""
    )
    bases = [
        b.__name__
        for b in cls.__bases__
        if b is not object and not (type_params and b is typing.Generic)
    ]
    base_str = f"({', '.join(bases)})" if bases else ""
    out = [f"class {name}{tp_str}{base_str}:"]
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
        elif mname in annotations and not callable(raw):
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
        elif isinstance(obj, typing.TypeAliasType):
            lines.append(f"type {name} = {_format_annotation(obj.__value__)}")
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


def _public_callables(sym: str, obj: object) -> list[tuple[str, object]]:
    if inspect.isfunction(obj):
        return [(f"piper_loader.{sym}", obj)]
    if not inspect.isclass(obj):
        return []
    result: list[tuple[str, object]] = []
    for attr_name, attr_val in obj.__dict__.items():
        if attr_name.startswith("_") and attr_name not in PUBLIC_DUNDERS:
            continue
        fn = (
            attr_val.__func__
            if isinstance(attr_val, (classmethod, staticmethod))
            else (attr_val.fget if isinstance(attr_val, property) else attr_val)
        )
        if callable(fn):
            result.append((f"piper_loader.{sym}.{attr_name}", fn))
    return result


def test_public_api_signatures_are_self_contained() -> None:
    """Block private parameter/type leaks, `Any`, and unexported type names in public APIs."""
    exported = set(piper_loader.__all__)
    private_param_leaks: list[str] = []
    for sym in sorted(piper_loader.__all__):
        obj = getattr(piper_loader, sym)
        exported.update(tp.__name__ for tp in getattr(obj, "__type_params__", ()))
        for qname, fn in _public_callables(sym, obj):
            exported.update(tp.__name__ for tp in getattr(fn, "__type_params__", ()))
            try:
                sig = inspect.signature(fn)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            private_param_leaks.extend(
                f"{qname}({pname})" for pname in sig.parameters if pname.startswith("_")
            )
    assert not private_param_leaks, (
        "Public API callables must not expose private '_'-prefixed parameters: "
        f"{sorted(private_param_leaks)}"
    )

    allowed_external = {
        "AbstractContextManager",
        "BaseException",
        "CollectiveCapabilities",
        "CollectiveMailbox",
        "CollectiveMailboxSpecs",
        "CollectiveOp",
        "CollectiveTransport",
        "False",
        "Iterable",
        "Iterator",
        "Literal",
        "Mapping",
        "Module",
        "ModuleList",
        "None",
        "Path",
        "Protocol",
        "QuantizedWeight",
        "RuntimeError",
        "Self",
        "Sequence",
        "Tensor",
        "TracebackType",
        "True",
        "WeightMetadataSpec",
    }
    private_type_leaks: list[str] = []
    unexported_type_refs: list[str] = []
    for line in _render_public_api().splitlines():
        stripped = line.strip()
        if not stripped.startswith(
            ("def ", "classmethod ", "staticmethod ", "property ", "property(rw) ", "field ", "type ")
        ):
            continue
        cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", "", stripped)
        private_type_leaks.extend(
            f"{tok} in {stripped}"
            for tok in re.findall(r"\b_[A-Za-z][A-Za-z0-9_]*\b", cleaned)
            if not (tok.startswith("__") and tok.endswith("__"))
        )
        unexported_type_refs.extend(
            f"{tok} in {stripped}"
            for tok in re.findall(r"\b[A-Z][A-Za-z0-9_]+\b", cleaned)
            if tok not in exported and tok not in allowed_external and not tok.isupper()
        )

    assert not private_type_leaks, (
        f"Public API snapshot leaks private '_'-prefixed names: {private_type_leaks}"
    )
    assert not unexported_type_refs, (
        "Public API signatures reference `Any` or unexported type names "
        "(export in __all__, narrow the type, or register an external type): "
        f"{unexported_type_refs}"
    )


@pytest.mark.parametrize(
    ("cls", "expected_factory"),
    [
        (piper_loader.FileSlice, "SafetensorsIndex"),
        (piper_loader.GpuRuntime, "GpuRuntime.auto"),
        (piper_loader.SafetensorsIndex, "SafetensorsIndex.open"),
    ],
)
def test_factory_only_types_reject_direct_init(cls: type[object], expected_factory: str) -> None:
    """Internal handle/factory-only types must raise TypeError on direct instantiation."""
    with pytest.raises(TypeError, match=re.escape(expected_factory)):
        cls()


def _strip_markdown_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans from Markdown text."""
    lines: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
                continue
            if marker[0] == fence[0] and len(marker) >= fence[1]:
                fence = None
                continue
        if fence is None:
            lines.append(re.sub(r"`[^`]*`", "", line))
    return "\n".join(lines)


def _markdown_heading_slugs(text: str) -> set[str]:
    """Compute GitHub-compatible heading anchor slugs for a Markdown document."""
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        fence_match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = (marker[0], len(marker))
            elif marker[0] == fence[0] and len(marker) >= fence[1]:
                fence = None
            continue
        if fence is not None:
            continue
        heading_match = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line)
        if not heading_match:
            continue
        raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading_match.group(1))
        raw = raw.replace("`", "").strip().lower()
        slug = re.sub(r"[^\w\- ]", "", raw).replace(" ", "-")
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        slugs.add(slug if seen == 0 else f"{slug}-{seen}")
    return slugs


def _markdown_link_violations(
    md_path: Path,
    text: str,
    repo_root: Path,
    slug_cache: dict[Path, set[str]],
) -> list[str]:
    """Return broken relative file paths and missing Markdown heading anchors in `md_path`."""
    issues: list[str] = []
    rel_src = md_path.resolve().relative_to(repo_root).as_posix()
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", _strip_markdown_code(text)):
        target = match.group(1).strip().split()[0].strip("<>")
        if not target or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
            continue
        rel_path, _, anchor = target.partition("#")
        resolved = (md_path.parent / rel_path).resolve() if rel_path else md_path.resolve()
        if not resolved.is_relative_to(repo_root) or not resolved.exists():
            issues.append(f"{rel_src}: broken link {target!r}")
            continue
        if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
            if resolved not in slug_cache:
                slug_cache[resolved] = _markdown_heading_slugs(resolved.read_text(encoding="utf-8"))
            if anchor not in slug_cache[resolved]:
                issues.append(f"{rel_src}: missing anchor #{anchor} in {target!r}")
    return issues


def test_markdown_links_and_anchors(tmp_path: Path) -> None:
    """Verify every relative Markdown link and #anchor across repo docs resolves."""
    synth_root = tmp_path.resolve()
    target_doc = synth_root / "target.md"
    target_doc.write_text("# Foo\n\n## Foo\n", encoding="utf-8")
    sample_doc = synth_root / "sample.md"
    sample_text = (
        "[ok](target.md#foo-1) [ext](https://example.com/nope)\n"
        "```md\n[ignored](missing.md)\n```\n"
        "[bad file](missing.md) [bad anchor](target.md#nope)\n"
    )
    sample_doc.write_text(sample_text, encoding="utf-8")
    synth_issues = _markdown_link_violations(sample_doc, sample_text, synth_root, {})
    assert len(synth_issues) == 2

    repo_root = REPO_ROOT.resolve()
    md_files = sorted(
        {
            *REPO_ROOT.glob("*.md"),
            *(REPO_ROOT / "docs").rglob("*.md"),
            *(REPO_ROOT / ".github").rglob("*.md"),
        }
    )
    assert md_files, "Expected repo Markdown files to check"
    slug_cache: dict[Path, set[str]] = {}
    issues = [
        issue
        for md_path in md_files
        for issue in _markdown_link_violations(
            md_path, md_path.read_text(encoding="utf-8"), repo_root, slug_cache
        )
    ]
    assert not issues, f"Broken Markdown links or heading anchors: {issues}"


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


_FORBIDDEN_HYGIENE_MODULES = frozenset({"weakref", "contextvars", "atexit"})
_FORBIDDEN_HYGIENE_DUNDERS = frozenset(
    {"__del__", "__setattr__", "__getattr__", "__getattribute__", "__slots__"}
)
_FORBIDDEN_HYGIENE_NAMES = frozenset(
    {"Any", "cast", "ContextVar", "__slots__", "setattr", "delattr", "lru_cache", "cached_property"}
)
_FORBIDDEN_ATTRS = frozenset(
    {"Any", "cast", *_FORBIDDEN_HYGIENE_DUNDERS, "lru_cache", "cached_property", "setattr", "delattr"}
)
_FORBIDDEN_QUALIFIED_ATTRS = frozenset({("functools", "cache"), ("threading", "local")})
_ALLOWED_MODULE_CALLS = frozenset({"frozenset", "tuple", "MappingProxyType"})
_MUTABLE_LITERAL_NODES = (ast.Dict, ast.List, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _check_module_level_state(rel: str, tree: ast.Module, violations: list[str]) -> None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            target_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value: ast.expr | None = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target_names = [stmt.target.id] if isinstance(stmt.target, ast.Name) else []
            value = stmt.value
        else:
            continue
        if target_names == ["__all__"] or value is None:
            continue
        if isinstance(value, _MUTABLE_LITERAL_NODES):
            violations.append(f"{rel}:{stmt.lineno}: forbidden module-level mutable container {target_names!r}")
        elif isinstance(value, ast.Call) and _call_name(value.func) not in _ALLOWED_MODULE_CALLS:
            violations.append(
                f"{rel}:{stmt.lineno}: forbidden module-level stateful call {_call_name(value.func)!r}"
            )


def _check_hygiene_import(rel: str, node: ast.Import | ast.ImportFrom, violations: list[str]) -> None:
    if isinstance(node, ast.Import):
        violations.extend(
            f"{rel}:{node.lineno}: forbidden import {alias.name!r}"
            for alias in node.names
            if alias.name.split(".")[0] in _FORBIDDEN_HYGIENE_MODULES
        )
        return
    mod = node.module or ""
    if mod.split(".")[0] in _FORBIDDEN_HYGIENE_MODULES:
        violations.append(f"{rel}:{node.lineno}: forbidden import from {mod!r}")
    forbidden_by_mod = {
        "typing": frozenset({"Any", "cast"}),
        "functools": frozenset({"lru_cache", "cache", "cached_property"}),
        "threading": frozenset({"local"}),
    }
    if (blocked := forbidden_by_mod.get(mod)) is not None:
        violations.extend(
            f"{rel}:{node.lineno}: forbidden {mod} import {alias.name!r}"
            for alias in node.names
            if alias.name in blocked
        )


def _check_hygiene_node(rel: str, node: ast.AST, violations: list[str]) -> None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        _check_hygiene_import(rel, node, violations)
    elif isinstance(node, ast.Global):
        violations.append(f"{rel}:{node.lineno}: forbidden global statement {node.names!r}")
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _FORBIDDEN_HYGIENE_DUNDERS:
        violations.append(f"{rel}:{node.lineno}: forbidden dunder method {node.name!r}")
    elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_HYGIENE_NAMES:
        violations.append(f"{rel}:{node.lineno}: forbidden {node.id!r} reference")
    elif isinstance(node, ast.Attribute) and (
        node.attr in _FORBIDDEN_ATTRS
        or (
            isinstance(node.value, ast.Name)
            and (node.value.id, node.attr) in _FORBIDDEN_QUALIFIED_ATTRS
        )
    ):
        violations.append(f"{rel}:{node.lineno}: forbidden .{node.attr} reference")
    elif isinstance(node, ast.keyword) and node.arg == "slots":
        violations.append(f"{rel}:{node.lineno}: forbidden dataclass slots= argument")
    elif isinstance(node, ast.ExceptHandler) and (
        node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
    ):
        violations.append(f"{rel}:{node.lineno}: forbidden broad except handler")


def _check_source_hygiene(rel: str, source: str) -> list[str]:
    violations: list[str] = []
    tree = ast.parse(source, filename=rel)
    _check_module_level_state(rel, tree, violations)
    for node in ast.walk(tree):
        _check_hygiene_node(rel, node, violations)
    for lineno, line in enumerate(source.splitlines(), start=1):
        if "# type: ignore" in line or "pyright: ignore" in line:
            violations.append(f"{rel}:{lineno}: forbidden type-ignore comment")
        if "B009" in line:
            violations.append(f"{rel}:{lineno}: forbidden noqa: B009 duck-typing escape")
    return violations


def test_src_hygiene_zero_any_cast_type_ignore_and_b009() -> None:
    """Enforce zero typing escapes, dynamic/global/lazy hooks, slots, and broad excepts in `src/piper_loader/`."""
    # Self-test positive and negative synthetic samples so the AST checks cannot silently drift.
    clean_sample = (
        "from types import MappingProxyType\n"
        "__all__ = ['A']\n"
        "_TABLE = MappingProxyType({'k': 1})\n"
        "_KEYS = frozenset({'a'})\n"
        "def f(x) -> object:\n"
        "    try:\n"
        "        return x.cache\n"
        "    except BaseException:\n"
        "        raise\n"
    )
    assert _check_source_hygiene("<clean>", clean_sample) == []

    bad_samples = [
        "import weakref\n",
        "import contextvars\n",
        "import atexit\n",
        "from functools import cache\n",
        "import functools\n@functools.cache\ndef f(): return 1\n",
        "from functools import lru_cache\n",
        "from functools import cached_property\n",
        "from threading import local\n",
        "import threading\ndef f(): return threading.local()\n",
        "def f(x): setattr(x, 'a', 1)\n",
        "def f(x): delattr(x, 'a')\n",
        "_BAD_LIST = []\n",
        "_BAD_DICT = {}\n",
        "import itertools\n_BAD_CNT = itertools.count(1)\n",
        "from dataclasses import dataclass\n@dataclass(slots=True)\nclass C:\n    x: int\n",
        "class C:\n    def __del__(self): pass\n",
        "def f():\n    global X\n",
        "def f():\n    try:\n        pass\n    except Exception:\n        pass\n",
    ]
    for sample in bad_samples:
        assert _check_source_hygiene("<bad>", sample), f"Expected violation for: {sample!r}"

    violations: list[str] = []
    for path in sorted((*PKG_DIR.glob("*.py"), *PKG_DIR.glob("*.pyi"))):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_check_source_hygiene(rel, path.read_text(encoding="utf-8")))

    assert not violations, "Source typing/hygiene violations:\n" + "\n".join(violations)
