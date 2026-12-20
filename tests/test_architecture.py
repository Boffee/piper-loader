"""Architecture guardrails: public API golden snapshot and module import DAG."""

from __future__ import annotations

import ast
import difflib
import inspect
import os
import re
import textwrap
import types
import typing
from pathlib import Path

import pytest

import piper_loader

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "src" / "piper_loader"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "public_api_snapshot.txt"

# Explicit acyclic layering for `src/piper_loader/*.py`.
# Lower layers (`_packing`, `checkpoint`, `host_store`, `_staging`, `_quantized`,
# `adapters`, `_adapters`, `_blocks`, `_slices`, `_tables`) must never import upward;
# sibling top-level subsystems (`model_loader`, `state_cache`, `collectives`) must
# never cross-import each other.
ALLOWED_INTERNAL_IMPORTS: dict[str, frozenset[str]] = {
    "_packing": frozenset(),
    "checkpoint": frozenset({"_core", "_packing"}),
    "host_store": frozenset({"_core", "checkpoint"}),
    "_staging": frozenset({"_core", "_packing", "checkpoint", "host_store"}),
    "_slices": frozenset({"_packing", "_staging", "checkpoint", "host_store"}),
    "_quantized": frozenset({"_staging", "checkpoint", "host_store"}),
    "_tables": frozenset({"_core", "_packing", "_quantized", "_staging", "checkpoint", "host_store"}),
    "adapters": frozenset({"_packing", "checkpoint"}),
    "_adapters": frozenset({"_quantized", "_staging", "adapters", "checkpoint", "host_store"}),
    "_blocks": frozenset({"_adapters", "_packing", "_quantized", "_staging", "checkpoint", "host_store"}),
    "model_loader": frozenset(
        {
            "_adapters",
            "_blocks",
            "_packing",
            "_slices",
            "_tables",
            "adapters",
            "checkpoint",
            "host_store",
        }
    ),
    "state_cache": frozenset({"_core", "_packing", "_staging", "host_store"}),
    "collectives": frozenset({"_core", "_staging", "host_store"}),
    "__init__": frozenset(
        {
            "_core",
            "adapters",
            "checkpoint",
            "collectives",
            "host_store",
            "model_loader",
            "state_cache",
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
        "Generator",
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


_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BRACE_PATH_RE = re.compile(r"^(.*)\{([^{}]+)\}(.*)$")
_REPO_PATH_PREFIXES = ("crates/", "src/", "tests/", "docs/", "tools/", ".github/")
_REPO_ROOT_FILES = frozenset(
    {
        "AGENTS.md",
        "CHANGELOG.md",
        "Cargo.toml",
        "README.md",
        "clippy.toml",
        "pyproject.toml",
        ".pre-commit-config.yaml",
    }
)

type _ModuleBindings = dict[str, set[str] | tuple[str, str] | None]


def _scan_markdown(text: str) -> tuple[list[str], list[tuple[int, str, str]], int | None]:
    """Return `(prose_lines, [(start_line, lang, dedented_body)], unclosed_line)`."""
    prose: list[str] = []
    blocks: list[tuple[int, str, str]] = []
    fence: tuple[str, int, int, str] | None = None
    buf: list[str] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        if fence is None:
            match = _FENCE_RE.match(line)
            if match:
                marker, info = match.group(1), match.group(2)
                if marker[0] == "~" or "`" not in info:
                    lang = info.strip().split()[0].lower() if info.strip() else ""
                    fence = (marker[0], len(marker), lineno, lang)
                    buf = []
                    prose.append("")
                    continue
            prose.append(line)
            continue

        stripped = line.strip()
        if len(stripped) >= fence[1] and set(stripped) == {fence[0]}:
            blocks.append((fence[2], fence[3], textwrap.dedent("\n".join(buf))))
            fence = None
            buf = []
        else:
            buf.append(line)
        prose.append("")

    return prose, blocks, (fence[2] if fence is not None else None)


def _markdown_heading_slugs(text: str) -> set[str]:
    """Compute GitHub-compatible heading anchor slugs for a Markdown document."""
    prose, _, _ = _scan_markdown(text)
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for line in prose:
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


def _check_markdown_links(
    md_path: Path,
    rel_src: str,
    prose: list[str],
    repo_root: Path,
    slug_cache: dict[Path, set[str]],
) -> list[str]:
    """Return broken relative file paths and missing Markdown heading anchors in `md_path`."""
    issues: list[str] = []
    for lineno, line in enumerate(prose, start=1):
        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", _INLINE_CODE_RE.sub("", line)):
            target = match.group(1).strip().split()[0].strip("<>")
            if not target or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            rel_path, _, anchor = target.partition("#")
            resolved = (md_path.parent / rel_path).resolve() if rel_path else md_path.resolve()
            if not resolved.is_relative_to(repo_root) or not resolved.exists():
                issues.append(f"{rel_src}:{lineno}: broken link {target!r}")
                continue
            if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
                if resolved not in slug_cache:
                    slug_cache[resolved] = _markdown_heading_slugs(resolved.read_text(encoding="utf-8"))
                if anchor not in slug_cache[resolved]:
                    issues.append(f"{rel_src}:{lineno}: missing anchor #{anchor} in {target!r}")
    return issues


def _exact_file(root: Path, *parts: str) -> Path | None:
    """Resolve `root / parts` requiring exact-case path components (safe on NTFS/APFS)."""
    cur = root
    for part in parts:
        if not cur.is_dir() or not any(entry.name == part for entry in cur.iterdir()):
            return None
        cur = cur / part
    return cur if cur.is_file() else None


def _module_source_file(module_name: str, src_root: Path) -> Path | None:
    parts = module_name.split(".")
    for candidate in (
        (*parts, "__init__.py"),
        (*parts[:-1], f"{parts[-1]}.py"),
        (*parts[:-1], f"{parts[-1]}.pyi"),
    ):
        if (found := _exact_file(src_root, *candidate)) is not None:
            return found
    return None


def _resolve_import_from_module(node: ast.ImportFrom, pkg_parts: tuple[str, ...]) -> str | None:
    if node.level > 0:
        up = node.level - 1
        if up > len(pkg_parts) or not node.module:
            return None
        return ".".join((*pkg_parts[: len(pkg_parts) - up], node.module))
    if node.module and (node.module == "piper_loader" or node.module.startswith("piper_loader.")):
        return node.module
    return None


def _collect_stmt_bindings(stmts: list[ast.stmt], pkg_parts: tuple[str, ...] = ()) -> _ModuleBindings:
    bindings: _ModuleBindings = {}
    for node in stmts:
        if isinstance(node, ast.ClassDef):
            bindings[node.name] = set(_collect_stmt_bindings(node.body))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bindings[node.name] = None
        elif isinstance(node, ast.TypeAlias):
            bindings[node.name.id] = None
        elif isinstance(node, ast.Assign):
            for name in (
                sub.id
                for target in node.targets
                for sub in ast.walk(target)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
            ):
                bindings.setdefault(name, None)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            bindings.setdefault(node.target.id, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bindings.setdefault(alias.asname or alias.name.partition(".")[0], None)
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            src_mod = _resolve_import_from_module(node, pkg_parts)
            bindings.update(
                (a.asname or a.name, (src_mod, a.name) if src_mod else None)
                for a in node.names
                if a.name != "*"
            )
    return bindings


def _load_module_bindings(
    mod_name: str,
    mod_file: Path,
    cache: dict[Path, _ModuleBindings],
) -> _ModuleBindings:
    if mod_file not in cache:
        tree = ast.parse(mod_file.read_text(encoding="utf-8"), filename=str(mod_file))
        parts = mod_name.split(".")
        pkg_parts = tuple(parts if mod_file.name == "__init__.py" else parts[:-1])
        cache[mod_file] = _collect_stmt_bindings(tree.body, pkg_parts)
    return cache[mod_file]


def _resolve_class_members(
    mod_name: str,
    symbol: str,
    src_root: Path,
    cache: dict[Path, _ModuleBindings],
) -> set[str] | None:
    seen: set[tuple[str, str]] = set()
    cur_mod, cur_sym = mod_name, symbol
    while (cur_mod, cur_sym) not in seen:
        seen.add((cur_mod, cur_sym))
        mod_file = _module_source_file(cur_mod, src_root)
        if mod_file is None:
            return None
        target = _load_module_bindings(cur_mod, mod_file, cache).get(cur_sym)
        if isinstance(target, set):
            return target
        if not isinstance(target, tuple):
            return None
        cur_mod, cur_sym = target
    return None


def _check_doc_python_blocks(
    rel_src: str,
    blocks: list[tuple[int, str, str]],
    unclosed: int | None,
    src_root: Path,
    cache: dict[Path, _ModuleBindings],
) -> list[str]:
    issues = [f"{rel_src}:{unclosed}: unclosed fenced code block"] if unclosed is not None else []
    for start_line, lang, content in blocks:
        if lang not in {"python", "py", "python3"}:
            continue
        try:
            tree = ast.parse(content, filename=f"{rel_src}:{start_line}")
        except SyntaxError as exc:
            issues.append(f"{rel_src}:{start_line + (exc.lineno or 1)}: Python syntax error: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.name == "piper_loader" or alias.name.startswith("piper_loader.")) and (
                        _module_source_file(alias.name, src_root) is None
                    ):
                        issues.append(f"{rel_src}:{start_line + node.lineno}: unknown module {alias.name!r}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (node.module == "piper_loader" or node.module.startswith("piper_loader."))
            ):
                lineno = start_line + node.lineno
                mod_file = _module_source_file(node.module, src_root)
                if mod_file is None:
                    issues.append(f"{rel_src}:{lineno}: unknown module {node.module!r}")
                    continue
                bindings = _load_module_bindings(node.module, mod_file, cache)
                for alias in node.names:
                    if alias.name == "*" or alias.name in bindings:
                        continue
                    if (
                        mod_file.name == "__init__.py"
                        and _module_source_file(f"{node.module}.{alias.name}", src_root) is not None
                    ):
                        continue
                    issues.append(f"{rel_src}:{lineno}: {alias.name!r} not found in {node.module!r}")
    return issues


def _expand_brace_paths(spec: str) -> list[str]:
    match = _BRACE_PATH_RE.match(spec)
    if not match:
        return [spec]
    prefix, body, suffix = match.groups()
    return [f"{prefix}{item.strip()}{suffix}" for item in body.split(",")]


def _check_piper_loader_ref(
    rel_src: str,
    lineno: int,
    span: str,
    src_root: Path,
    cache: dict[Path, _ModuleBindings],
) -> str | None:
    head = span.split("(", 1)[0].strip().removesuffix(".*")
    parts = head.split(".")
    if not all(p.isidentifier() for p in parts):
        return None
    mod_name = ""
    mod_file: Path | None = None
    mod_len = 0
    for length in range(len(parts), 0, -1):
        cand_name = ".".join(parts[:length])
        cand = _module_source_file(cand_name, src_root)
        if cand is not None:
            mod_name, mod_file, mod_len = cand_name, cand, length
            break
    if mod_file is None:
        return f"{rel_src}:{lineno}: stale piper_loader reference `{span}`"
    rest = parts[mod_len:]
    if not rest:
        return None
    bindings = _load_module_bindings(mod_name, mod_file, cache)
    if rest[0] not in bindings or len(rest) > 2:
        return f"{rel_src}:{lineno}: stale piper_loader reference `{span}`"
    if len(rest) == 2:
        members = _resolve_class_members(mod_name, rest[0], src_root, cache)
        if members is None or rest[1] not in members:
            return f"{rel_src}:{lineno}: stale piper_loader reference `{span}`"
    return None


def _check_repo_path_ref(rel_src: str, lineno: int, span: str, repo_root: Path) -> list[str]:
    issues: list[str] = []
    for expanded in _expand_brace_paths(span):
        if "*" in expanded:
            if not any(p.resolve().is_relative_to(repo_root) for p in repo_root.glob(expanded)):
                issues.append(f"{rel_src}:{lineno}: unmatched path glob `{expanded}`")
        else:
            target = (repo_root / expanded).resolve()
            if not target.is_relative_to(repo_root) or not target.exists():
                issues.append(f"{rel_src}:{lineno}: missing referenced path `{expanded}`")
    return issues


def _check_doc_inline_refs(
    rel_src: str,
    prose: list[str],
    repo_root: Path,
    src_root: Path,
    cache: dict[Path, _ModuleBindings],
) -> list[str]:
    issues: list[str] = []
    for lineno, line in enumerate(prose, start=1):
        for match in _INLINE_CODE_RE.finditer(line):
            span = match.group(1).strip()
            if not span:
                continue
            if span.startswith("piper_loader."):
                if (err := _check_piper_loader_ref(rel_src, lineno, span, src_root, cache)) is not None:
                    issues.append(err)
            elif not any(ch.isspace() for ch in span) and (
                span in _REPO_ROOT_FILES or span.startswith(_REPO_PATH_PREFIXES)
            ):
                issues.extend(_check_repo_path_ref(rel_src, lineno, span, repo_root))
    return issues


def _check_markdown_file(
    md_path: Path,
    text: str,
    repo_root: Path,
    src_root: Path,
    slug_cache: dict[Path, set[str]],
    bindings_cache: dict[Path, _ModuleBindings],
    *,
    check_hygiene: bool = True,
) -> list[str]:
    rel_src = md_path.resolve().relative_to(repo_root).as_posix()
    prose, blocks, unclosed = _scan_markdown(text)
    issues = _check_markdown_links(md_path, rel_src, prose, repo_root, slug_cache)
    if check_hygiene:
        issues.extend(_check_doc_python_blocks(rel_src, blocks, unclosed, src_root, bindings_cache))
        issues.extend(_check_doc_inline_refs(rel_src, prose, repo_root, src_root, bindings_cache))
    return issues


def test_markdown_links_and_anchors(tmp_path: Path) -> None:
    """Verify relative Markdown links, #anchors, fenced Python blocks, and repo paths resolve."""
    synth_root = tmp_path.resolve()
    synth_src = synth_root / "src"
    (synth_src / "piper_loader").mkdir(parents=True)
    (synth_src / "piper_loader" / "loader.py").write_text(
        "class Loader:\n    def load(self) -> None: ...\n",
        encoding="utf-8",
    )
    (synth_src / "piper_loader" / "__init__.py").write_text(
        "from .loader import Loader\ndef ok(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (synth_root / "crates" / "a").mkdir(parents=True)
    (synth_root / "crates" / "a" / "foo.rs").write_text("", encoding="utf-8")
    target_doc = synth_root / "target.md"
    target_doc.write_text("# Foo\n\n## Foo\n", encoding="utf-8")
    sample_doc = synth_root / "sample.md"
    sample_text = (
        "[ok](target.md#foo-1) [ext](https://example.com/nope)\n"
        "```md\n[ignored](missing.md)\n```\n"
        "[bad file](missing.md) [bad anchor](target.md#nope)\n"
        "Paths: `crates/a/{foo,missing}.rs` `src/piper_loader/*.py` `src/piper_loader/nope/*.py`\n"
        "Refs: `piper_loader.Loader.load` `piper_loader.Loader.nope`\n"
        "Calls: `piper_loader.ok(1, 2)` `piper_loader.ghost(1, 2)`\n"
        "```python\nfrom piper_loader import Loader, ok, missing_sym\n```\n"
        "```python\ndef broken(:\n```\n"
        "```python\nx = 1\n"
    )
    sample_doc.write_text(sample_text, encoding="utf-8")
    assert _module_source_file("piper_loader.Loader", synth_src) is None
    assert _module_source_file("piper_loader.loader", synth_src) == synth_src / "piper_loader" / "loader.py"
    synth_issues = _check_markdown_file(sample_doc, sample_text, synth_root, synth_src, {}, {})
    assert len(synth_issues) == 9, synth_issues
    assert any("broken link 'missing.md'" in e for e in synth_issues)
    assert any("missing anchor #nope" in e for e in synth_issues)
    assert any("missing.rs" in e for e in synth_issues)
    assert any("nope/*.py" in e for e in synth_issues)
    assert any("piper_loader.Loader.nope" in e for e in synth_issues)
    assert any("piper_loader.ghost(1, 2)" in e for e in synth_issues)
    assert any("missing_sym" in e for e in synth_issues)
    assert any("syntax error" in e for e in synth_issues)
    assert any("unclosed fenced code block" in e for e in synth_issues)

    repo_root = REPO_ROOT.resolve()
    src_root = repo_root / "src"
    md_files = sorted(
        {
            *REPO_ROOT.glob("*.md"),
            *(REPO_ROOT / "docs").rglob("*.md"),
            *(REPO_ROOT / ".github").rglob("*.md"),
        }
    )
    assert md_files, "Expected repo Markdown files to check"
    slug_cache: dict[Path, set[str]] = {}
    bindings_cache: dict[Path, _ModuleBindings] = {}
    issues = [
        issue
        for md_path in md_files
        for issue in _check_markdown_file(
            md_path,
            md_path.read_text(encoding="utf-8"),
            repo_root,
            src_root,
            slug_cache,
            bindings_cache,
            check_hygiene=md_path.name != "CHANGELOG.md",
        )
    ]
    assert not issues, "Markdown/doc hygiene violations:\n" + "\n".join(issues)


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
    mod: str,
    targets: list[str],
    allowed: frozenset[str],
    used: set[str],
    violations: list[str],
) -> None:
    for target in targets:
        used.add(target)
        if target not in allowed:
            violations.append(f"{mod}: disallowed internal import {target!r}")


def _is_importlib_mod(name: str) -> bool:
    return name == "importlib" or name.startswith("importlib.")


def _check_import_from(
    mod: str,
    node: ast.ImportFrom,
    allowed: frozenset[str],
    used: set[str],
    violations: list[str],
) -> None:
    names = [a.name for a in node.names]
    if node.level > 0:
        pkg_parts = mod.split("/")[:-1]
        up = node.level - 1
        if up > len(pkg_parts):
            violations.append(f"{mod}:{node.lineno}: relative import escapes package")
            return
        base = pkg_parts[: len(pkg_parts) - up]
        targets = (
            ["/".join((*base, *node.module.split(".")))]
            if node.module
            else ["/".join((*base, name)) for name in names]
        )
        _check_internal_targets(mod, targets, allowed, used, violations)
    elif node.module and (node.module == "piper_loader" or node.module.startswith("piper_loader.")):
        parts = node.module.split(".")
        targets = ["/".join(parts[1:])] if len(parts) > 1 else names
        _check_internal_targets(mod, targets, allowed, used, violations)
    elif node.module:
        if _is_importlib_mod(node.module):
            violations.append(f"{mod}:{node.lineno}: disallowed dynamic import {node.module!r}")
        _check_external_import(mod, node.module, names, violations)


def _check_import(
    mod: str,
    node: ast.Import,
    allowed: frozenset[str],
    used: set[str],
    violations: list[str],
) -> None:
    for alias in node.names:
        if _is_importlib_mod(alias.name):
            violations.append(f"{mod}:{node.lineno}: disallowed dynamic import {alias.name!r}")
        elif alias.name == "piper_loader" or alias.name.startswith("piper_loader."):
            parts = alias.name.split(".")
            target = "/".join(parts[1:]) if len(parts) > 1 else "__init__"
            _check_internal_targets(mod, [target], allowed, used, violations)
        else:
            _check_external_import(mod, alias.name, [], violations)


def _is_private_attr(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _root_expr_name(expr: ast.expr) -> str | None:
    cur = expr
    while True:
        if isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        else:
            break
    return cur.id if isinstance(cur, ast.Name) else None


def _record_external_bindings(
    node: ast.Import | ast.ImportFrom,
    external_bindings: dict[str, str],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            if top in FORBIDDEN_PRIVATE_PREFIXES:
                external_bindings[alias.asname or top] = alias.name if alias.asname else top
    elif node.level == 0 and node.module and node.module.split(".", 1)[0] in FORBIDDEN_PRIVATE_PREFIXES:
        for alias in node.names:
            if alias.name != "*":
                external_bindings[alias.asname or alias.name] = f"{node.module}.{alias.name}"


def _check_module_imports(mod: str, source: str, allowed: frozenset[str], violations: list[str]) -> None:
    tree = ast.parse(source, filename=mod)
    top_level_imports = {id(stmt) for stmt in tree.body if isinstance(stmt, (ast.Import, ast.ImportFrom))}
    used_internal: set[str] = set()
    external_bindings: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if id(node) not in top_level_imports:
                violations.append(f"{mod}:{node.lineno}: deferred non-top-level import")
            _record_external_bindings(node, external_bindings)
            _check_import_from(mod, node, allowed, used_internal, violations)
        elif isinstance(node, ast.Import):
            if id(node) not in top_level_imports:
                violations.append(f"{mod}:{node.lineno}: deferred non-top-level import")
            _record_external_bindings(node, external_bindings)
            _check_import(mod, node, allowed, used_internal, violations)
        elif (isinstance(node, ast.Name) and node.id == "__import__") or (
            isinstance(node, ast.Attribute) and node.attr in {"__import__", "import_module"}
        ):
            violations.append(f"{mod}:{node.lineno}: disallowed dynamic import")

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and _is_private_attr(node.attr)
            and (root := _root_expr_name(node.value)) in external_bindings
        ):
            violations.append(
                f"{mod}:{node.lineno}: private external attribute access "
                f"{external_bindings[root]}.{node.attr!r}"
            )
        elif (
            isinstance(node, ast.Call)
            and _call_name(node.func) in {"getattr", "hasattr"}
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _is_private_attr(node.args[1].value)
            and (root := _root_expr_name(node.args[0])) in external_bindings
        ):
            violations.append(
                f"{mod}:{node.lineno}: private external attribute access "
                f"{external_bindings[root]}.{node.args[1].value!r}"
            )

    for stale in sorted(allowed - used_internal):
        violations.append(f"{mod}: stale allowed internal import {stale!r}")


def test_module_import_dag_and_boundaries() -> None:
    _assert_dag(ALLOWED_INTERNAL_IMPORTS)

    # Self-test boundary, stale-edge, deferred-import, dynamic-import, and subpackage checks.
    synth_violations: list[str] = []
    _check_module_imports(
        "sub/mod",
        (
            "from .forbidden import x\n"
            "import torch as t\n"
            "import torch.cuda\n"
            "from torch._dynamo import config\n"
            "from piper_kernels import cache as pk_cache\n"
            "def f():\n"
            "    from ..ok import y\n"
            "    imp = __import__\n"
            "    return (\n"
            "        il.import_module('x'),\n"
            "        imp('y'),\n"
            "        t.cuda._lazy_init,\n"
            "        torch.empty(1)._cdata,\n"
            "        getattr(t, '_dynamo', None),\n"
            "        hasattr(pk_cache, '_internal'),\n"
            "        pk_cache._priv,\n"
            "        t.__version__,\n"
            "        getattr(t.version, 'hip', None),\n"
            "    )\n"
            "class C:\n"
            "    import importlib.util\n"
            "import importlib as il\n"
        ),
        frozenset({"ok", "stale_dep"}),
        synth_violations,
    )
    assert any("disallowed internal import 'sub/forbidden'" in v for v in synth_violations)
    assert any("stale allowed internal import 'stale_dep'" in v for v in synth_violations)
    assert any("private external module import 'torch._dynamo'" in v for v in synth_violations)
    assert any("private external attribute access torch.'_lazy_init'" in v for v in synth_violations)
    assert any("private external attribute access torch.'_cdata'" in v for v in synth_violations)
    assert any("private external attribute access torch.'_dynamo'" in v for v in synth_violations)
    assert any("private external attribute access piper_kernels.cache.'_internal'" in v for v in synth_violations)
    assert any("private external attribute access piper_kernels.cache.'_priv'" in v for v in synth_violations)
    assert not any("__version__" in v for v in synth_violations)
    assert not any("'hip'" in v for v in synth_violations)
    assert sum("deferred non-top-level import" in v for v in synth_violations) == 2
    assert sum("disallowed dynamic import" in v for v in synth_violations) == 4

    py_files = sorted(PKG_DIR.rglob("*.py"))
    discovered = {p.relative_to(PKG_DIR).with_suffix("").as_posix() for p in py_files}
    assert discovered == set(ALLOWED_INTERNAL_IMPORTS), (
        f"Module list changed; update ALLOWED_INTERNAL_IMPORTS in {__file__}: "
        f"added={sorted(discovered - set(ALLOWED_INTERNAL_IMPORTS))}, "
        f"removed={sorted(set(ALLOWED_INTERNAL_IMPORTS) - discovered)}"
    )

    violations: list[str] = []
    for path in py_files:
        mod = path.relative_to(PKG_DIR).with_suffix("").as_posix()
        _check_module_imports(mod, path.read_text(encoding="utf-8"), ALLOWED_INTERNAL_IMPORTS[mod], violations)

    assert not violations, "Architecture boundary violations:\n" + "\n".join(violations)


_FORBIDDEN_HYGIENE_MODULES = frozenset({"weakref", "contextvars", "atexit"})
_FORBIDDEN_HYGIENE_DUNDERS = frozenset(
    {"__del__", "__setattr__", "__delattr__", "__getattr__", "__getattribute__", "__slots__"}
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
        "def f(x): object.__delattr__(x, 'a')\n",
        "_BAD_LIST = []\n",
        "_BAD_DICT = {}\n",
        "import itertools\n_BAD_CNT = itertools.count(1)\n",
        "from dataclasses import dataclass\n@dataclass(slots=True)\nclass C:\n    x: int\n",
        "class C:\n    def __del__(self): pass\n",
        "class C:\n    def __delattr__(self, name): pass\n",
        "def f():\n    global X\n",
        "def f():\n    try:\n        pass\n    except Exception:\n        pass\n",
    ]
    for sample in bad_samples:
        assert _check_source_hygiene("<bad>", sample), f"Expected violation for: {sample!r}"

    violations: list[str] = []
    for path in sorted((*PKG_DIR.rglob("*.py"), *PKG_DIR.rglob("*.pyi"))):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_check_source_hygiene(rel, path.read_text(encoding="utf-8")))

    assert not violations, "Source typing/hygiene violations:\n" + "\n".join(violations)
