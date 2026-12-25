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
from pathlib import Path, PureWindowsPath

import pytest

import piper_loader
from piper_loader import _core
from tools import check_architecture

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "src" / "piper_loader"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "public_api_snapshot.txt"

PUBLIC_DUNDERS = frozenset(
    {"__init__", "__enter__", "__exit__", "__len__", "__contains__", "__getitem__", "__iter__"}
)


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
        "UPDATE_API_SNAPSHOT=1 uv run --no-sync pytest tests/test_architecture.py"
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
            "regenerate with: UPDATE_API_SNAPSHOT=1 uv run --no-sync pytest tests/test_architecture.py\n\n"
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
        "Callable",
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
        (piper_loader.FileTensor, "SafetensorsIndex"),
        (piper_loader.GpuRuntime, "GpuRuntime.create_auto"),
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
        "ARCHITECTURE.md",
        "CHANGELOG.md",
        "Cargo.toml",
        "README.md",
        "architecture.toml",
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


_ParamSig = tuple[str, str, bool]


def _stub_params(fn: ast.FunctionDef, *, strip_first: str | None = None) -> list[_ParamSig]:
    posonly = fn.args.posonlyargs
    pos = [*posonly, *fn.args.args]
    first_default = len(pos) - len(fn.args.defaults)
    out: list[_ParamSig] = [
        (
            arg.arg,
            "POSITIONAL_ONLY" if idx < len(posonly) else "POSITIONAL_OR_KEYWORD",
            idx >= first_default,
        )
        for idx, arg in enumerate(pos)
    ]
    if strip_first is not None and out and out[0][0] == strip_first:
        out = out[1:]
    if fn.args.vararg is not None:
        out.append((fn.args.vararg.arg, "VAR_POSITIONAL", False))
    out.extend(
        (arg.arg, "KEYWORD_ONLY", default is not None)
        for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True)
    )
    if fn.args.kwarg is not None:
        out.append((fn.args.kwarg.arg, "VAR_KEYWORD", False))
    return out


def _runtime_params(obj: object, *, strip_first: str | None = None) -> list[_ParamSig] | None:
    try:
        sig = inspect.signature(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    out: list[_ParamSig] = [
        (p.name, p.kind.name, p.default is not inspect.Parameter.empty) for p in sig.parameters.values()
    ]
    if strip_first is not None and out and out[0][0] == strip_first:
        out = out[1:]
    return out


def _stub_decorator_names(fn: ast.FunctionDef) -> set[str]:
    return {dec.id for dec in fn.decorator_list if isinstance(dec, ast.Name)}


def _check_core_ffi_member(
    cname: str,
    mname: str,
    rt_cls: type[object],
    rt_attr: object,
    st_fn: ast.FunctionDef,
    issues: list[str],
) -> None:
    decs = _stub_decorator_names(st_fn)
    if "property" in decs:
        if not isinstance(rt_attr, (types.GetSetDescriptorType, property)):
            issues.append(f"{cname}.{mname}: stub declares @property, runtime is {type(rt_attr).__name__}")
    elif "staticmethod" in decs:
        if not isinstance(rt_attr, staticmethod):
            issues.append(f"{cname}.{mname}: stub declares @staticmethod, runtime is {type(rt_attr).__name__}")
        elif (rt_p := _runtime_params(getattr(rt_cls, mname))) != (st_p := _stub_params(st_fn)):
            issues.append(f"{cname}.{mname}: runtime={rt_p} != stub={st_p}")
    elif "classmethod" in decs:
        if not isinstance(rt_attr, (classmethod, types.ClassMethodDescriptorType)):
            issues.append(f"{cname}.{mname}: stub declares @classmethod, runtime is {type(rt_attr).__name__}")
        elif (rt_p := _runtime_params(getattr(rt_cls, mname))) != (
            st_p := _stub_params(st_fn, strip_first="cls")
        ):
            issues.append(f"{cname}.{mname}: runtime={rt_p} != stub={st_p}")
    elif isinstance(
        rt_attr, (types.GetSetDescriptorType, property, staticmethod, classmethod, types.ClassMethodDescriptorType)
    ):
        issues.append(f"{cname}.{mname}: stub declares method, runtime is {type(rt_attr).__name__}")
    elif (rt_p := _runtime_params(rt_attr, strip_first="self")) != (
        st_p := _stub_params(st_fn, strip_first="self")
    ):
        issues.append(f"{cname}.{mname}: runtime={rt_p} != stub={st_p}")


def _check_core_ffi_class(cname: str, rt_cls: type[object], st_cls: ast.ClassDef, issues: list[str]) -> None:
    st_defs = {item.name: item for item in st_cls.body if isinstance(item, ast.FunctionDef)}
    st_init = st_defs.get("__init__")
    rt_init = _runtime_params(rt_cls)
    has_rt_ctor = "__new__" in rt_cls.__dict__ or "__init__" in rt_cls.__dict__
    if st_init is not None:
        if not has_rt_ctor and not issubclass(rt_cls, BaseException):
            issues.append(f"{cname}.__init__: stub declares constructor, but runtime class is not constructible")
        elif rt_init != (st_p := _stub_params(st_init, strip_first="self")):
            issues.append(f"{cname}.__init__: runtime={rt_init} != stub={st_p}")
    elif has_rt_ctor and not issubclass(rt_cls, BaseException):
        issues.append(f"{cname}.__init__: runtime constructor params {rt_init} missing from stub")

    for dunder in sorted(k for k in st_defs if k.startswith("__") and k != "__init__"):
        if not hasattr(rt_cls, dunder):
            issues.append(f"{cname}.{dunder}: declared in stub but missing at runtime")
        elif (rt_p := _runtime_params(getattr(rt_cls, dunder), strip_first="self")) != (
            st_p := _stub_params(st_defs[dunder], strip_first="self")
        ):
            issues.append(f"{cname}.{dunder}: runtime={rt_p} != stub={st_p}")

    st_members = {k: v for k, v in st_defs.items() if not k.startswith("_")}
    rt_members = {k: v for k, v in rt_cls.__dict__.items() if not k.startswith("_")}
    if set(rt_members) != set(st_members):
        issues.append(
            f"{cname} members mismatch: missing_in_stub={sorted(set(rt_members) - set(st_members))}, "
            f"extra_in_stub={sorted(set(st_members) - set(rt_members))}"
        )

    for mname in sorted(set(rt_members) & set(st_members)):
        _check_core_ffi_member(cname, mname, rt_cls, rt_members[mname], st_members[mname], issues)


def _stub_top_level_consts(tree: ast.Module) -> set[str]:
    out: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and not stmt.target.id.startswith("_"):
            out.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            out.update(t.id for t in stmt.targets if isinstance(t, ast.Name) and not t.id.startswith("_"))
    return out


def _check_core_ffi_stub(core_mod: object, stub_source: str) -> list[str]:
    """Compare runtime PyO3 extension module attributes/signatures against `_core.pyi` AST."""
    tree = ast.parse(stub_source, filename="_core.pyi")
    stub_classes = {s.name: s for s in tree.body if isinstance(s, ast.ClassDef) and not s.name.startswith("_")}
    stub_funcs = {s.name: s for s in tree.body if isinstance(s, ast.FunctionDef) and not s.name.startswith("_")}
    stub_consts = _stub_top_level_consts(tree)

    rt_classes: dict[str, type[object]] = {}
    rt_funcs: dict[str, object] = {}
    rt_consts: set[str] = set()
    for name in sorted(dir(core_mod)):
        if name.startswith("_"):
            continue
        obj = getattr(core_mod, name)
        if inspect.isclass(obj):
            rt_classes[name] = obj
        elif callable(obj):
            rt_funcs[name] = obj
        else:
            rt_consts.add(name)

    issues: list[str] = []
    if set(rt_classes) != set(stub_classes):
        issues.append(
            f"top-level classes mismatch: missing_in_stub={sorted(set(rt_classes) - set(stub_classes))}, "
            f"extra_in_stub={sorted(set(stub_classes) - set(rt_classes))}"
        )
    if set(rt_funcs) != set(stub_funcs):
        issues.append(
            f"top-level functions mismatch: missing_in_stub={sorted(set(rt_funcs) - set(stub_funcs))}, "
            f"extra_in_stub={sorted(set(stub_funcs) - set(rt_funcs))}"
        )
    if rt_consts != stub_consts:
        issues.append(
            f"top-level constants mismatch: missing_in_stub={sorted(rt_consts - stub_consts)}, "
            f"extra_in_stub={sorted(stub_consts - rt_consts)}"
        )

    for fname in sorted(set(rt_funcs) & set(stub_funcs)):
        rt_p = _runtime_params(rt_funcs[fname])
        st_p = _stub_params(stub_funcs[fname])
        if rt_p != st_p:
            issues.append(f"function {fname}: runtime={rt_p} != stub={st_p}")

    for cname in sorted(set(rt_classes) & set(stub_classes)):
        _check_core_ffi_class(cname, rt_classes[cname], stub_classes[cname], issues)
    return issues


def test_core_ffi_matches_pyi_stub() -> None:
    """Verify compiled PyO3 `piper_loader._core` matches `src/piper_loader/_core.pyi`."""
    # Negative self-test proving missing members, kind/ctor/kwonly/vararg/dunder/const drift fail.
    fake_mod = types.SimpleNamespace(
        MAGIC=42,
        top_fn=lambda x, y=1: None,
        kw_fn=lambda x, y=1: None,
        Widget=type(
            "Widget",
            (),
            {
                "__init__": lambda self, alpha: None,
                "__len__": lambda self: 0,
                "size": property(lambda self: 0),
                "make": staticmethod(lambda count=2: None),
                "from_cfg": classmethod(lambda cls, cfg: None),
                "run": lambda self, tensor_slice: None,
            },
        ),
        Opaque=type("Opaque", (), {}),
        ZeroCtor=type("ZeroCtor", (), {"__init__": lambda self: None}),
    )
    drifted_stub = textwrap.dedent(
        """
        def top_fn(x: int, z: int = 1) -> None: ...
        def kw_fn(x: int, *, y: int = 1) -> None: ...
        class Widget:
            def __init__(self, beta: int) -> None: ...
            def __len__(self, extra: int) -> int: ...
            def size(self) -> int: ...
            @staticmethod
            def make(count: int) -> None: ...
            @classmethod
            def from_cfg(cls, *args: object) -> None: ...
            def run(self, slice: object) -> None: ...
            def ghost(self) -> None: ...
        class Opaque:
            def __init__(self) -> None: ...
        class ZeroCtor: ...
        """
    )
    drift = _check_core_ffi_stub(fake_mod, drifted_stub)
    assert any("missing_in_stub=['MAGIC']" in e for e in drift), drift
    assert any("function top_fn" in e for e in drift), drift
    assert any("function kw_fn" in e for e in drift), drift
    assert any("Widget.__init__" in e for e in drift), drift
    assert any("Widget.__len__" in e for e in drift), drift
    assert any("Widget.size: stub declares method" in e for e in drift), drift
    assert any("Widget.make" in e for e in drift), drift
    assert any("Widget.from_cfg" in e for e in drift), drift
    assert any("Widget.run" in e for e in drift), drift
    assert any("extra_in_stub=['ghost']" in e for e in drift), drift
    assert any("Opaque.__init__: stub declares constructor" in e for e in drift), drift
    assert any("ZeroCtor.__init__: runtime constructor params" in e for e in drift), drift

    stub_path = PKG_DIR / "_core.pyi"
    issues = _check_core_ffi_stub(_core, stub_path.read_text(encoding="utf-8"))
    assert not issues, "PyO3 _core <-> _core.pyi stub drift:\n" + "\n".join(issues)


def test_architecture_manifest_and_doc_are_satisfied() -> None:
    """Enforce `architecture.toml` across Rust + Python and verify `ARCHITECTURE.md` is in sync."""
    analysis = check_architecture.analyze_architecture(REPO_ROOT)
    assert not analysis.violations, "Architecture guardrail violations:\n" + "\n".join(analysis.violations)

    doc_path = REPO_ROOT / analysis.manifest.doc_path
    assert doc_path.is_file(), f"Missing generated {analysis.manifest.doc_path}"
    expected = check_architecture.render_architecture_doc(analysis)
    actual = doc_path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"{analysis.manifest.doc_path} is out of date; run: "
        "uv run --no-sync python tools/check_architecture.py --write-doc"
    )
    report = check_architecture.format_report(analysis)
    assert "Unified Rust + Python Architecture Scorecard" in report


def _write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8", newline="\n")


def _base_synthetic_repo(root: Path, manifest_toml: str, extra: dict[str, str] | None = None) -> Path:
    files: dict[str, str] = {
        "architecture.toml": manifest_toml,
        "src/demo/__init__.py": "from .api import run\n__all__ = ['run']\n",
        "src/demo/api.py": (
            "from . import _core\n"
            "from .prim import helper\n"
            "class Facade:\n"
            "    def __init__(self) -> None:\n"
            "        self._raw = _core\n"
            "    def ok_ffi(self, x: int) -> int:\n"
            "        return self._raw.ping(x)\n"
            "def run(x: int) -> int:\n"
            "    return helper(x) + 1\n"
        ),
        "src/demo/prim.py": "def helper(x: int) -> int:\n    return x\n",
        "src/demo/_core.pyi": "def ping(x: int) -> int: ...\n",
        "src/lib.rs": "use piper_loader_core::{ExportedErr, store};\n",
        "crates/core/src/lib.rs": (
            "pub mod err;\n"
            "pub mod store;\n"
            "pub use self::err::CoreErr as ExportedErr;\n"
            "#[cfg(test)]\n"
            "pub(crate) fn test_only() { let _ = crate::store::a::X; }\n"
        ),
        "crates/core/src/err.rs": (
            "pub struct CoreErr;\n"
            "mod inner {\n"
            "    use super::CoreErr;\n"
            "    pub fn _keep() -> CoreErr { CoreErr }\n"
            "}\n"
        ),
        "crates/core/src/store/mod.rs": (
            "pub mod a;\n"
            "pub mod b;\n"
            "#[cfg(test)]\n"
            "mod tests;\n"
            "use crate::err::CoreErr;\n"
        ),
        "crates/core/src/store/a.rs": (
            "pub const X: char = '\"';\n"
            "const S: &str = \"crate::err::fake\";\n"
            "const R: &str = r#\"crate::err::raw\"#;\n"
            "#[cfg(test)]\n"
            "const TEST_ARR: [u8; 2] = [0; 2];\n"
            "#[cfg(test)]\n"
            "const TEST_EXPR: usize = { 1 } + crate::store::b::Y;\n"
            "#[cfg(test)]\n"
            "mod tests { use super::b; }\n"
        ),
        "crates/core/src/store/b/mod.rs": "pub mod leaf;\npub mod other;\npub const Y: usize = 1;\nuse super::a::X;\n",
        "crates/core/src/store/b/leaf.rs": "pub const L: usize = 1;\n",
        "crates/core/src/store/b/other.rs": "use super::leaf::L;\n",
        "crates/core/src/store/tests.rs": "use super::b;\n",
    }
    if extra:
        files.update(extra)
    _write_tree(root, files)
    return root / "architecture.toml"


_BASE_MANIFEST = """
doc_path = "ARCHITECTURE.md"
python_root = "src/demo"
rust_core_root = "crates/core/src"
rust_ffi_root = "src"

[layers]
order = ["py_api", "py_prim", "ffi", "rs_rt", "rs_prim"]

[metrics]
max_components = 7
max_diagram_edges = 10
max_import_chain_depth = 6
max_behavioral_inheritance_depth = 1
max_file_loc = 50

[policy]
forbidden_external_private_prefixes = ["piper_kernels", "torch"]
passthrough_exempt_targets = ["_core", "self._raw"]

[seams]
registered = []

[components.py_init]
path = "src/demo/__init__.py"
layer = "py_api"
tier = 2
owns = "init"
deps = ["py_api"]

[components.py_api]
path = "src/demo/api.py"
layer = "py_api"
tier = 2
owns = "api"
deps = ["ffi_core", "py_prim"]

[components.py_prim]
path = "src/demo/prim.py"
layer = "py_prim"
tier = 1
owns = "prim"

[components.ffi_core]
paths = ["src/lib.rs", "src/demo/_core.pyi"]
layer = "ffi"
tier = 1
owns = "ffi"
deps = ["rs_err", "rs_store"]

[components.rs_store]
path = "crates/core/src/store"
layer = "rs_rt"
tier = 1
owns = "store"
deps = ["rs_err"]

[components.rs_err]
path = "crates/core/src/err.rs"
layer = "rs_prim"
tier = 1
owns = "err"

[debt]
passthrough_callables = []

[debt.file_loc]
"""


def test_architecture_checker_rejects_violations(tmp_path: Path) -> None:
    """Negative and lifecycle tests for every rule enforced by `tools/check_architecture.py`."""
    # 1. Baseline unified Rust + Python synthetic repo passes and CLI --write-doc / --check-doc work.
    ok_root = tmp_path / "ok"
    ok_manifest = _base_synthetic_repo(ok_root, _BASE_MANIFEST)
    assert check_architecture.analyze_architecture(ok_root, ok_manifest).violations == ()
    assert check_architecture.main(["--manifest", str(ok_manifest), "--check-doc"]) == 1
    assert check_architecture.main(["--manifest", str(ok_manifest), "--write-doc", "--report"]) == 0
    assert check_architecture.main(["--manifest", str(ok_manifest), "--check-doc"]) == 0

    # 2. Invalid schema raises ValueError.
    bad_schema = tmp_path / "bad_schema.toml"
    bad_schema.write_text("extra_key = 1\n" + _BASE_MANIFEST, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        check_architecture.load_manifest(bad_schema)

    # 3. Rust + Python DAG violations, unregistered files, sibling cycles, deferred/dynamic/private attrs,
    #    unregistered seams, inheritance depth, pure pass-throughs, file LOC, and stale debt entries.
    bad_root = tmp_path / "bad"
    bad_manifest_text = (
        _BASE_MANIFEST.replace("registered = []", 'registered = ["demo.prim:StaleSeam"]')
        .replace("passthrough_callables = []", 'passthrough_callables = ["demo.api:gone"]')
        .replace(
            "[debt.file_loc]",
            '[debt.file_loc]\n"src/demo/prim.py" = 60\n"src/demo/api.py" = 60\n"src/demo/missing.py" = 60',
        )
        .replace('deps = ["rs_err"]', 'deps = ["rs_err", "py_prim"]')
        .replace("max_components = 7", "max_components = 5")
        .replace("max_diagram_edges = 10", "max_diagram_edges = 2")
        .replace("max_import_chain_depth = 6", "max_import_chain_depth = 2")
    )
    bad_manifest = _base_synthetic_repo(
        bad_root,
        bad_manifest_text,
        extra={
            "src/demo/orphan.py": "X = 1\n",
            "crates/core/src/orphan.rs": "pub const Y: u8 = 1;\n",
            "src/demo/prim.py": (
                "import builtins\n"
                "import importlib as il\n"
                "import torch as t\n"
                "import torch.cuda\n"
                "from abc import ABC\n"
                "from dataclasses import dataclass\n"
                "from piper_kernels import cache as pk_cache\n"
                "from torch._dynamo import config\n"
                "from typing import Protocol\n"
                "from .api import Facade\n"
                "class UnregProto(Protocol):\n"
                "    def f(self) -> None: ...\n"
                "class UnregAbc(ABC): pass\n"
                "class Base: pass\n"
                "class Mid(Base): pass\n"
                "class Deep(Mid): pass\n"
                "@dataclass\n"
                "class DataA: x: int\n"
                "@dataclass\n"
                "class DataB(DataA): y: int\n"
                "@dataclass\n"
                "class DataC(DataB): z: int\n"
                "class Proxy:\n"
                "    def __init__(self, inner: Base) -> None:\n"
                "        self._inner = inner\n"
                "    def bad_proxy(self, x: int) -> int:\n"
                "        return self._inner.work(x)\n"
                "def bad_fn(x: int) -> int:\n"
                "    return helper(x)\n"
                "def helper(x: int) -> int:\n"
                "    from . import _core\n"
                "    imp = __import__\n"
                "    _ = (\n"
                "        il.import_module('x'),\n"
                "        imp('y'),\n"
                "        t.cuda._lazy_init,\n"
                "        torch.empty(1)._cdata,\n"
                "        getattr(t, '_dynamo', None),\n"
                "        builtins.getattr(t, '_hidden', None),\n"
                "        hasattr(pk_cache, '_internal'),\n"
                "        pk_cache._priv,\n"
                "        t.__version__,\n"
                "        getattr(t.version, 'hip', None),\n"
                "    )\n"
                "    return x\n"
                + "\n".join(f"C_{i} = {i}" for i in range(20))
                + "\n"
            ),
            # Introduce a Rust `super::` crate-root upward edge + top-level and nested sibling cycles.
            "crates/core/src/err.rs": "use super::store::a::X;\npub struct CoreErr;\n",
            "crates/core/src/store/a.rs": "use crate::{store::b::Y};\npub const X: u8 = 1;\n",
            "crates/core/src/store/b/leaf.rs": "use super::other;\npub const L: usize = 1;\n",
        },
    )
    bad = check_architecture.analyze_architecture(bad_root, bad_manifest)
    v = bad.violations
    expected_substrings = (
        "unregistered source file (add to architecture.toml): src/demo/orphan.py",
        "unregistered source file (add to architecture.toml): crates/core/src/orphan.rs",
        "disallowed dependency py_prim -> py_api",
        "declare 'py_api' in [components.py_prim].deps",
        "upward layer dependency py_prim (py_prim) -> py_api (py_api)",
        "dependencies must flow top-to-bottom per [layers].order",
        "disallowed dependency rs_err -> rs_store",
        "cyclic component dependency",
        "break cycle into a 1-way DAG",
        "cyclic internal Rust submodule dependency in 'rs_store' (store):",
        "cyclic internal Rust submodule dependency in 'rs_store' (store::b):",
        "break sibling cycle into a 1-way DAG",
        "manifest: upward layer dependency rs_store (rs_rt) -> py_prim (py_prim)",
        "manifest: stale dependency 'py_prim' on component 'rs_store'",
        "remove from [components.rs_store].deps",
        "deferred non-top-level import (move import to module top level)",
        "disallowed dynamic import (use static top-level imports)",
        "private external module import 'torch._dynamo'",
        "use public APIs; private external internals are banned",
        "private external attribute access torch.'_lazy_init'",
        "private external attribute access torch.'_cdata'",
        "getattr(torch, '_dynamo')",
        "getattr(torch, '_hidden')",
        "hasattr(piper_kernels.cache, '_internal')",
        "piper_kernels.cache.'_priv'",
        "unregistered Protocol/ABC seam: demo.prim:UnregProto",
        "prefer concrete types, or register in [seams].registered",
        "unregistered Protocol/ABC seam: demo.prim:UnregAbc",
        "manifest: stale [seams] entry: demo.prim:StaleSeam",
        "max_behavioral_inheritance_depth exceeded (2 > 1): demo.prim:Deep (favor composition over inheritance)",
        "pure pass-through callable: demo.prim:Proxy.bad_proxy",
        "call target directly instead of wrapping",
        "pure pass-through callable: demo.prim:bad_fn",
        "manifest: stale [debt].passthrough_callables 'demo.api:gone'",
        "max_file_loc exceeded",
        "split into focused modules",
        "manifest: stale [debt.file_loc] 'src/demo/api.py'",
        "manifest: stale [debt.file_loc] missing file 'src/demo/missing.py'",
        "max_components exceeded (6 > 5) (consolidate modules",
        "max_diagram_edges exceeded",
        "simplify wiring or justify raising [metrics].max_diagram_edges",
        "max_import_chain_depth exceeded",
        "flatten layering or justify raising [metrics].max_import_chain_depth",
    )
    for needle in expected_substrings:
        assert any(needle in e for e in v), f"Missing {needle!r} in {v}"
    for exempt in ("__version__", "'hip'", "DataC", "ok_ffi"):
        assert not any(exempt in e for e in v), f"Unexpected {exempt!r} in {v}"
    assert check_architecture.main(["--manifest", str(bad_manifest)]) == 1


@pytest.mark.parametrize(
    ("lib_reexport", "err_ref"),
    [
        ("pub use store::StoreHandle;", "pub fn leak(_: &crate::StoreHandle) {}"),
        ("pub(crate) use store::InternalStore;", "pub fn leak(_: &super::InternalStore) {}"),
    ],
)
def test_architecture_checker_resolves_rust_crate_root_reexports(
    tmp_path: Path, lib_reexport: str, err_ref: str
) -> None:
    """Intra-core `crate::` / `super::` refs to crate-root reexports must not bypass the DAG."""
    manifest = _base_synthetic_repo(
        tmp_path,
        _BASE_MANIFEST,
        extra={
            "crates/core/src/lib.rs": (
                "pub mod err;\n"
                "pub mod store;\n"
                "pub use self::err::CoreErr as ExportedErr;\n"
                f"{lib_reexport}\n"
            ),
            "crates/core/src/err.rs": f"pub struct CoreErr;\n{err_ref}\n",
        },
    )
    v = check_architecture.analyze_architecture(tmp_path, manifest).violations
    for needle in (
        "disallowed dependency rs_err -> rs_store: crates/core/src/err.rs",
        "upward layer dependency rs_err (rs_prim) -> rs_store (rs_rt): crates/core/src/err.rs",
        "cyclic component dependency: rs_err -> rs_store -> rs_err",
    ):
        assert any(needle in e for e in v), f"Missing {needle!r} in {v}"


def test_architecture_checker_multifile_ffi_rust_tests_dir_and_py_intra_cycles(tmp_path: Path) -> None:
    """Enforce multi-file FFI crates, ignore Rust `tests/` subdirs, and catch intra-component Py cycles."""
    manifest_text = (
        _BASE_MANIFEST.replace(
            'path = "src/demo/prim.py"',
            'paths = ["src/demo/prim.py", "src/demo/prim_b.py", "src/demo/sub"]',
        )
        .replace(
            'paths = ["src/lib.rs", "src/demo/_core.pyi"]',
            'paths = ["src/lib.rs", "src/ffi_a.rs", "src/ffi_b.rs", "src/sub", "src/demo/_core.pyi"]',
        )
        .replace('deps = ["rs_err", "rs_store"]', 'deps = ["rs_err"]')
    )
    root = tmp_path / "full"
    manifest = _base_synthetic_repo(
        root,
        manifest_text,
        extra={
            # Multi-file FFI crate: unregistered orphan, undeclared/external mod, nested submod cycle,
            # disallowed core edge in submodule, top-level a <-> b cycle, and ignored FFI tests/ dir.
            "src/lib.rs": (
                "mod ffi_a;\nmod ffi_b;\nmod sub;\nmod external_only;\n"
                "#[cfg(test)]\nmod tests;\nuse piper_loader_core::ExportedErr;\n"
            ),
            "src/ffi_a.rs": "use crate::ffi_b::B;\nuse piper_loader_core::store;\npub const A: u8 = 1;\n",
            "src/ffi_b.rs": "use super::ffi_a::A;\npub const B: u8 = 2;\n",
            "src/sub/mod.rs": "pub mod x;\npub mod y;\n",
            "src/sub/x.rs": "use super::y::Y;\npub const X: u8 = 1;\n",
            "src/sub/y.rs": "use crate::sub::x::X;\npub const Y: u8 = 2;\n",
            "src/ffi_orphan.rs": "pub const Z: u8 = 0;\n",
            "src/tests/ignored.rs": "use piper_loader_core::store;\n",
            # Rust `tests/` subdirectory under core must be ignored as non-production test code.
            "crates/core/src/store/tests/extra.rs": (
                "use crate::err::CoreErr;\n" + "\n".join(f"const T_{i}: u8 = {i};" for i in range(60)) + "\n"
            ),
            # Intra-component Python cycles: flat sibling cycle + subpackage `from ..sub import b` cycle.
            "src/demo/prim.py": "from .prim_b import other\ndef helper(x: int) -> int:\n    return other(x) + 1\n",
            "src/demo/prim_b.py": "from .prim import helper\ndef other(x: int) -> int:\n    return x\n",
            "src/demo/sub/__init__.py": "",
            "src/demo/sub/a.py": "from ..sub import b\ndef fa() -> int:\n    return b.fb()\n",
            "src/demo/sub/b.py": "from .a import fa\ndef fb() -> int:\n    return fa()\n",
        },
    )
    v = check_architecture.analyze_architecture(root, manifest).violations
    for needle in (
        "unregistered source file (add to architecture.toml): src/ffi_orphan.rs",
        "unregistered Rust module declared in src/lib.rs: external_only",
        "disallowed dependency ffi_core -> rs_store: src/ffi_a.rs",
        "cyclic internal Rust submodule dependency in 'ffi_core' (ffi_core): ffi_a -> ffi_b -> ffi_a",
        "cyclic internal Rust submodule dependency in 'ffi_core' (sub): x -> y -> x",
        "cyclic Python module dependency: prim -> prim_b -> prim",
        "cyclic Python module dependency: sub/a -> sub/b -> sub/a",
    ):
        assert any(needle in e for e in v), f"Missing {needle!r} in {v}"
    for ignored in ("store/tests/extra.rs", "src/tests/ignored.rs", "src/lib.rs: tests"):
        assert not any(ignored in e for e in v), f"Unexpected test-subdir violation {ignored!r} in {v}"

    # Missing crate root `lib.rs` must be flagged for both rust_ffi_root and rust_core_root.
    no_lib = tmp_path / "no_lib"
    no_lib_manifest = _base_synthetic_repo(
        no_lib,
        _BASE_MANIFEST.replace('paths = ["src/lib.rs", "src/demo/_core.pyi"]', 'paths = ["src/demo/_core.pyi"]'),
    )
    (no_lib / "src" / "lib.rs").unlink()
    (no_lib / "crates" / "core" / "src" / "lib.rs").unlink()
    v_missing = check_architecture.analyze_architecture(no_lib, no_lib_manifest).violations
    assert any("manifest: rust_ffi_root missing lib.rs: src/lib.rs" in e for e in v_missing), v_missing
    assert any("manifest: rust_core_root missing lib.rs: crates/core/src/lib.rs" in e for e in v_missing), v_missing

    # Cross-platform PureWindowsPath checks for Rust test filtering and module path mapping.
    assert check_architecture._is_rust_test_path(PureWindowsPath(r"host_store\tests\extra.rs"))
    assert check_architecture._is_rust_test_path(PureWindowsPath(r"host_store\tests.rs"))
    assert not check_architecture._is_rust_test_path(PureWindowsPath(r"host_store\test_helpers.rs"))
    assert check_architecture._rust_module_path(PureWindowsPath("lib.rs")) == ()
    assert check_architecture._rust_module_path(PureWindowsPath(r"sub\mod.rs")) == ("sub",)
    assert check_architecture._rust_module_path(PureWindowsPath(r"sub\x.rs")) == ("sub", "x")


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
_FORBIDDEN_IMPORTS_BY_MOD = {
    "typing": frozenset({"Any", "cast"}),
    "functools": frozenset({"lru_cache", "cache", "cached_property"}),
    "threading": frozenset({"local"}),
}
_ALLOWED_MODULE_CALLS = frozenset({"frozenset", "tuple", "MappingProxyType"})
_MUTABLE_LITERAL_NODES = (ast.Dict, ast.List, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)

_RAII_HINT = "use Rust RAII guards in src/guards.rs for unclosed teardown"
_CONTEXT_HINT = "pass explicit handles/state instead of thread/context-local globals"
_TYPING_ESCAPE_HINT = "narrow types explicitly; typing/duck-typing escapes are banned in src/piper_loader/"
_LAZY_CACHE_HINT = "use explicit instance state; hidden lazy caches are banned"
_ATTR_HOOK_HINT = "use explicit fields/methods; dynamic attribute hooks are banned"
_SLOTS_HINT = "omit __slots__ / dataclass slots= in src/piper_loader/"
_MODULE_STATE_HINT = "keep mutable state instance-owned; wrap constants in MappingProxyType/frozenset/tuple"
_BROAD_EXCEPT_HINT = "catch specific exception types (or re-raising BaseException for cleanup)"

_HYGIENE_HINTS: dict[str, str] = {
    **dict.fromkeys(("weakref", "atexit", "__del__"), _RAII_HINT),
    **dict.fromkeys(("contextvars", "ContextVar", "local"), _CONTEXT_HINT),
    **dict.fromkeys(("Any", "cast"), _TYPING_ESCAPE_HINT),
    **dict.fromkeys(("lru_cache", "cache", "cached_property"), _LAZY_CACHE_HINT),
    **dict.fromkeys(
        ("setattr", "delattr", "__setattr__", "__delattr__", "__getattr__", "__getattribute__"),
        _ATTR_HOOK_HINT,
    ),
    **dict.fromkeys(("__slots__", "slots"), _SLOTS_HINT),
}


def _fmt_hygiene(rel: str, lineno: int, msg: str, hint: str) -> str:
    return f"{rel}:{lineno}: {msg} ({hint})"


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
            violations.append(
                _fmt_hygiene(
                    rel,
                    stmt.lineno,
                    f"forbidden module-level mutable container {target_names!r}",
                    _MODULE_STATE_HINT,
                )
            )
        elif isinstance(value, ast.Call) and _call_name(value.func) not in _ALLOWED_MODULE_CALLS:
            violations.append(
                _fmt_hygiene(
                    rel,
                    stmt.lineno,
                    f"forbidden module-level stateful call {_call_name(value.func)!r}",
                    _MODULE_STATE_HINT,
                )
            )


def _check_hygiene_import(rel: str, node: ast.Import | ast.ImportFrom, violations: list[str]) -> None:
    if isinstance(node, ast.Import):
        violations.extend(
            _fmt_hygiene(
                rel, node.lineno, f"forbidden import {alias.name!r}", _HYGIENE_HINTS[alias.name.split(".")[0]]
            )
            for alias in node.names
            if alias.name.split(".")[0] in _FORBIDDEN_HYGIENE_MODULES
        )
        return
    mod = node.module or ""
    root_mod = mod.split(".")[0]
    if root_mod in _FORBIDDEN_HYGIENE_MODULES:
        violations.append(_fmt_hygiene(rel, node.lineno, f"forbidden import from {mod!r}", _HYGIENE_HINTS[root_mod]))
    if (blocked := _FORBIDDEN_IMPORTS_BY_MOD.get(mod)) is not None:
        violations.extend(
            _fmt_hygiene(rel, node.lineno, f"forbidden {mod} import {alias.name!r}", _HYGIENE_HINTS[alias.name])
            for alias in node.names
            if alias.name in blocked
        )


def _check_hygiene_node(rel: str, node: ast.AST, violations: list[str]) -> None:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        _check_hygiene_import(rel, node, violations)
    elif isinstance(node, ast.Global):
        violations.append(
            _fmt_hygiene(rel, node.lineno, f"forbidden global statement {node.names!r}", _MODULE_STATE_HINT)
        )
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in _FORBIDDEN_HYGIENE_DUNDERS:
        violations.append(
            _fmt_hygiene(rel, node.lineno, f"forbidden dunder method {node.name!r}", _HYGIENE_HINTS[node.name])
        )
    elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_HYGIENE_NAMES:
        violations.append(_fmt_hygiene(rel, node.lineno, f"forbidden {node.id!r} reference", _HYGIENE_HINTS[node.id]))
    elif isinstance(node, ast.Attribute) and (
        node.attr in _FORBIDDEN_ATTRS
        or (
            isinstance(node.value, ast.Name)
            and (node.value.id, node.attr) in _FORBIDDEN_QUALIFIED_ATTRS
        )
    ):
        violations.append(
            _fmt_hygiene(rel, node.lineno, f"forbidden .{node.attr} reference", _HYGIENE_HINTS[node.attr])
        )
    elif isinstance(node, ast.keyword) and node.arg == "slots":
        violations.append(_fmt_hygiene(rel, node.lineno, "forbidden dataclass slots= argument", _SLOTS_HINT))
    elif isinstance(node, ast.ExceptHandler) and (
        node.type is None or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
    ):
        violations.append(_fmt_hygiene(rel, node.lineno, "forbidden broad except handler", _BROAD_EXCEPT_HINT))


def _check_source_hygiene(rel: str, source: str) -> list[str]:
    violations: list[str] = []
    tree = ast.parse(source, filename=rel)
    _check_module_level_state(rel, tree, violations)
    for node in ast.walk(tree):
        _check_hygiene_node(rel, node, violations)
    for lineno, line in enumerate(source.splitlines(), start=1):
        if "# type: ignore" in line or "pyright: ignore" in line:
            violations.append(_fmt_hygiene(rel, lineno, "forbidden type-ignore comment", _TYPING_ESCAPE_HINT))
        if "B009" in line:
            violations.append(_fmt_hygiene(rel, lineno, "forbidden noqa: B009 duck-typing escape", _TYPING_ESCAPE_HINT))
    return violations


def test_src_hygiene_zero_any_cast_type_ignore_and_b009() -> None:
    """Enforce zero typing escapes, dynamic/global/lazy hooks, slots, and broad excepts in `src/piper_loader/`."""
    all_forbidden_tokens = (
        _FORBIDDEN_HYGIENE_MODULES
        | _FORBIDDEN_HYGIENE_DUNDERS
        | _FORBIDDEN_HYGIENE_NAMES
        | _FORBIDDEN_ATTRS
        | {attr for _, attr in _FORBIDDEN_QUALIFIED_ATTRS}
        | {sym for syms in _FORBIDDEN_IMPORTS_BY_MOD.values() for sym in syms}
        | {"slots"}
    )
    assert all_forbidden_tokens <= _HYGIENE_HINTS.keys()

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

    bad_samples: list[tuple[str, str]] = [
        ("import weakref\n", "src/guards.rs"),
        ("import contextvars\n", "explicit handles/state"),
        ("import atexit\n", "src/guards.rs"),
        ("from typing import Any\n", "narrow types explicitly"),
        ("from typing import cast\n", "narrow types explicitly"),
        ("from functools import cache\n", "hidden lazy caches"),
        ("import functools\n@functools.cache\ndef f(): return 1\n", "hidden lazy caches"),
        ("from functools import lru_cache\n", "hidden lazy caches"),
        ("from functools import cached_property\n", "hidden lazy caches"),
        ("from threading import local\n", "explicit handles/state"),
        ("import threading\ndef f(): return threading.local()\n", "explicit handles/state"),
        ("def f(x): setattr(x, 'a', 1)\n", "dynamic attribute hooks"),
        ("def f(x): delattr(x, 'a')\n", "dynamic attribute hooks"),
        ("def f(x): object.__delattr__(x, 'a')\n", "dynamic attribute hooks"),
        ("_BAD_LIST = []\n", "MappingProxyType"),
        ("_BAD_DICT = {}\n", "MappingProxyType"),
        ("import itertools\n_BAD_CNT = itertools.count(1)\n", "MappingProxyType"),
        ("class C:\n    __slots__ = ()\n", "omit __slots__"),
        ("from dataclasses import dataclass\n@dataclass(slots=True)\nclass C:\n    x: int\n", "omit __slots__"),
        ("class C:\n    def __del__(self): pass\n", "src/guards.rs"),
        ("class C:\n    def __delattr__(self, name): pass\n", "dynamic attribute hooks"),
        ("def f():\n    global X\n", "MappingProxyType"),
        ("def f():\n    try:\n        pass\n    except Exception:\n        pass\n", "specific exception types"),
        ("x = 1  # type: ignore\n", "narrow types explicitly"),
        ("x = 1  # noqa: B009\n", "narrow types explicitly"),
    ]
    for sample, expected_hint in bad_samples:
        found = _check_source_hygiene("<bad>", sample)
        assert found, f"Expected violation for: {sample!r}"
        assert any(expected_hint in msg for msg in found), f"Expected hint {expected_hint!r} in {found}"

    violations: list[str] = []
    for path in sorted((*PKG_DIR.rglob("*.py"), *PKG_DIR.rglob("*.pyi"))):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_check_source_hygiene(rel, path.read_text(encoding="utf-8")))

    assert not violations, "Source typing/hygiene violations:\n" + "\n".join(violations)
