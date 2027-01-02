"""Shared manifest discovery and Rust lexical/token scanner for governance tools.

Used by both ``tools/check_architecture.py`` and ``tools/check_vocabulary.py`` so
``architecture.toml`` file ownership discovery and Rust lexical stripping/tokenization
have a single source of truth.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "architecture.toml"

RUST_BRACKETS: dict[str, str] = {"(": ")", "[": "]", "{": "}", "#[": "]", "#![": "]"}
RUST_CLOSERS: frozenset[str] = frozenset({")", "]", "}"})
RUST_CONST_FN_NEXT: frozenset[str] = frozenset({"fn", "unsafe", "extern"})
_RUST_SEMI_KEYWORDS: frozenset[str] = frozenset({"use", "static", "type", "let"})
_RUST_ITEM_KEYWORDS: frozenset[str] = frozenset(
    {"mod", "fn", "struct", "enum", "trait", "impl", "extern", "union", "macro_rules"}
)

_RUST_COMMENT_OR_LIT_RE = re.compile(
    r"/\*"
    r"|//[^\n]*"
    r'|(?<![A-Za-z0-9_])[bc]?r(#*)"[\s\S]*?"\1'
    r'|(?:(?<![A-Za-z0-9_])[bc])?"(?:\\[\s\S]|[^"\\])*"'
    r"|(?<![A-Za-z0-9_])b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'"
)
_RUST_TOKEN_RE = re.compile(r"#!\[|#\[|->|=>|::|'[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|[{}()\[\]<>;,:!=&*]")


@dataclass(frozen=True)
class SourceLayout:
    """Minimal ``architecture.toml`` source-root and component-path mapping."""

    python_root: str
    rust_core_root: str
    rust_ffi_root: str
    component_paths: dict[str, tuple[str, ...]]


def norm_rel_path(path_str: str) -> str:
    return path_str.strip("/")


def _require_nonempty_str(section: str, key: str, value: object) -> str:
    if not isinstance(value, str) or not norm_rel_path(value):
        raise ValueError(f"architecture.toml [{section}]: '{key}' must be a non-empty string")
    return norm_rel_path(value)


def parse_component_paths(section: str, cfg: Mapping[str, object]) -> tuple[str, ...]:
    """Validate and extract a component's ``path`` or ``paths`` specification."""
    if ("path" in cfg) == ("paths" in cfg):
        raise ValueError(f"architecture.toml [{section}]: set exactly one of 'path' or 'paths'")
    if "path" in cfg:
        return (_require_nonempty_str(section, "path", cfg["path"]),)
    raw_paths = cfg["paths"]
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError(f"architecture.toml [{section}]: 'paths' must be a non-empty list of strings")
    return tuple(_require_nonempty_str(section, "paths", item) for item in raw_paths)


def load_source_layout(manifest_path: Path = DEFAULT_MANIFEST) -> SourceLayout:
    """Load source roots and component path specs from ``architecture.toml``."""
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("architecture.toml [root]: expected a table")
    comps_raw = raw.get("components", {})
    if not isinstance(comps_raw, dict):
        raise ValueError("architecture.toml [components]: expected a table")
    component_paths: dict[str, tuple[str, ...]] = {}
    for name, body in comps_raw.items():
        if not isinstance(name, str) or not isinstance(body, dict):
            raise ValueError(f"architecture.toml [components.{name}]: expected a table")
        component_paths[name] = parse_component_paths(f"components.{name}", body)
    return SourceLayout(
        python_root=_require_nonempty_str("root", "python_root", raw.get("python_root")),
        rust_core_root=_require_nonempty_str("root", "rust_core_root", raw.get("rust_core_root")),
        rust_ffi_root=_require_nonempty_str("root", "rust_ffi_root", raw.get("rust_ffi_root")),
        component_paths=component_paths,
    )


def is_rust_test_path(rel: PurePath) -> bool:
    """Return True for non-production Rust test files (``tests.rs`` or under ``tests/``)."""
    return rel.name == "tests.rs" or "tests" in rel.parts[:-1]


def rust_module_path(rel_to_rust_root: PurePath) -> tuple[str, ...]:
    """Return crate-relative module segments for a ``.rs`` file (``lib.rs``/``mod.rs`` map to parent)."""
    parts = list(rel_to_rust_root.parts)
    if parts[-1] == "mod.rs" or parts == ["lib.rs"]:
        parts.pop()
    else:
        parts[-1] = parts[-1].removesuffix(".rs")
    return tuple(parts)


def discover_rust_crate(crate_dir: Path, *, include_lib: bool) -> list[Path]:
    """Discover production ``.rs`` files under ``crate_dir`` excluding test modules."""
    if not crate_dir.is_dir():
        return []
    return [
        path
        for path in sorted(crate_dir.rglob("*.rs"))
        if (include_lib or path.relative_to(crate_dir).as_posix() != "lib.rs")
        and not is_rust_test_path(path.relative_to(crate_dir))
    ]


def discover_source_files(layout: SourceLayout, repo_root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Discover all production Python, Rust FFI, and Rust core source files."""
    py_dir = repo_root / layout.python_root
    return (
        sorted((*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi"))) if py_dir.is_dir() else [],
        discover_rust_crate(repo_root / layout.rust_ffi_root, include_lib=True),
        discover_rust_crate(repo_root / layout.rust_core_root, include_lib=False),
    )


def map_files_to_components(
    files: Sequence[Path],
    component_paths: Mapping[str, tuple[str, ...]],
    repo_root: Path,
) -> tuple[list[tuple[Path, str, str]], list[str]]:
    """Map discovered files to owning components, returning ``(mapped, ownership_errors)``."""
    mapped: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        matched = [
            name
            for name, specs in component_paths.items()
            if any(rel == spec or rel.startswith(f"{spec}/") for spec in specs)
        ]
        if not matched:
            errors.append(f"unregistered source file (add to architecture.toml): {rel}")
        elif len(matched) > 1:
            errors.append(f"ambiguous ownership for {rel}: matched {sorted(matched)}")
        else:
            mapped.append((path, rel, matched[0]))
    return mapped, errors


# --- Shared Rust lexical stripper & token-stream primitives -------------------


def strip_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments (including nested ``/* */``) and string/char literals with whitespace."""
    out: list[str] = []
    pos, n = 0, len(src)
    while (match := _RUST_COMMENT_OR_LIT_RE.search(src, pos)) is not None:
        out.append(src[pos : match.start()])
        if match.group(0) == "/*":
            depth, i, newlines = 1, match.end(), 0
            while i < n and depth > 0:
                if src[i : i + 2] == "/*":
                    depth, i = depth + 1, i + 2
                elif src[i : i + 2] == "*/":
                    depth, i = depth - 1, i + 2
                else:
                    newlines += src[i] == "\n"
                    i += 1
            out.append("\n" * newlines if newlines else " ")
            pos = i
        else:
            newlines = match.group(0).count("\n")
            out.append("\n" * newlines if newlines else " ")
            pos = match.end()
    out.append(src[pos:])
    return "".join(out)


def tokenize_rust(source: str) -> list[str]:
    """Strip Rust comments/literals and tokenize into structural symbols and identifiers."""
    return _RUST_TOKEN_RE.findall(strip_rust_comments_and_strings(source))


def skip_group(tokens: Sequence[str], i: int) -> int:
    """Return index just past the matching closing delimiter for ``tokens[i]``."""
    open_tok = tokens[i]
    close = ">" if open_tok == "<" else RUST_BRACKETS[open_tok]
    nested_angles = open_tok == "<"
    i += 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == close:
            return i + 1
        i = skip_group(tokens, i) if (tok in RUST_BRACKETS or (nested_angles and tok == "<")) else i + 1
    return len(tokens)


def _try_skip_type_angles(tokens: Sequence[str], i: int) -> int | None:
    """Return index past a balanced ``<...>`` type-argument list, or ``None`` if not a generic list."""
    j, n = i + 1, len(tokens)
    while j < n:
        tok = tokens[j]
        if tok == ">":
            return j + 1
        if tok in {";", "{", "}", ")", "]", ":"}:
            return None
        if tok in RUST_BRACKETS:
            j = skip_group(tokens, j)
        elif tok == "<":
            nested = _try_skip_type_angles(tokens, j)
            if nested is None:
                return None
            j = nested
        else:
            j += 1
    return None


def _cfg_predicate_requires_test(pred: Sequence[str]) -> bool:
    """Return True iff a ``cfg(...)`` predicate unconditionally requires ``test``."""
    if list(pred) == ["test"]:
        return True
    if len(pred) >= 4 and pred[0] == "all" and pred[1] == "(" and pred[-1] == ")":
        inner = pred[2:-1]
        pos = 0
        while pos < len(inner):
            end = find_token(inner, pos, frozenset({","}), angles=False)
            if _cfg_predicate_requires_test(inner[pos:end]):
                return True
            pos = end + 1
    return False


def _is_cfg_test_attr(inner: Sequence[str]) -> bool:
    return (
        len(inner) >= 4
        and inner[0] == "cfg"
        and inner[1] == "("
        and inner[-1] == ")"
        and _cfg_predicate_requires_test(inner[2:-1])
    )


def find_token(
    tokens: Sequence[str], i: int, stops: frozenset[str], *, angles: bool = True, try_type_angles: bool = False
) -> int:
    """Advance past balanced groups until a token in ``stops`` (or end of ``tokens``)."""
    while i < len(tokens):
        tok = tokens[i]
        if tok in stops:
            return i
        if tok in RUST_BRACKETS or (angles and tok == "<"):
            i = skip_group(tokens, i)
        elif try_type_angles and tok == "<" and (after := _try_skip_type_angles(tokens, i)) is not None:
            i = after
        else:
            i += 1
    return len(tokens)


def skip_rust_attrs(tokens: Sequence[str], i: int, pending_attrs: set[str] | None = None) -> tuple[int, bool]:
    """Skip consecutive ``#[...]`` attributes, collecting leaf names and flagging ``#[cfg(test)]``."""
    is_cfg_test = False
    while i < len(tokens) and tokens[i] == "#[":
        end = skip_group(tokens, i)
        inner = tokens[i + 1 : end - 1]
        if _is_cfg_test_attr(inner):
            is_cfg_test = True
        elif pending_attrs is not None:
            head_end = find_token(inner, 0, frozenset({"(", "="}), angles=False)
            if head_end > 0 and inner[head_end - 1].isidentifier():
                pending_attrs.add(inner[head_end - 1])
        i = end
    return i, is_cfg_test


def skip_rust_qualifiers(tokens: Sequence[str], i: int) -> int:
    """Skip leading visibility/item qualifiers (``pub(...)``, ``async``, ``unsafe``, ``extern``, ``const fn``)."""
    n = len(tokens)
    while i < n:
        tok, nxt = tokens[i], (tokens[i + 1] if i + 1 < n else "")
        if tok == "pub":
            i = skip_group(tokens, i + 1) if nxt == "(" else i + 1
        elif (
            tok in {"default", "async", "unsafe"}
            or (tok == "extern" and nxt != "{")
            or (tok == "const" and nxt in RUST_CONST_FN_NEXT)
        ):
            i += 1
        else:
            break
    return i


def skip_cfg_test_item(tokens: Sequence[str], i: int) -> int:
    """Skip the item, statement, or expression guarded by ``#[cfg(test)]`` starting at ``i``."""
    n = len(tokens)
    q = skip_rust_qualifiers(tokens, i)
    if q >= n:
        return n
    kw = tokens[q]
    if kw in _RUST_SEMI_KEYWORDS or (kw == "const" and (q + 1 >= n or tokens[q + 1] not in RUST_CONST_FN_NEXT)):
        stops, angles, try_type_angles = frozenset({";"}), False, False
    elif kw in _RUST_ITEM_KEYWORDS:
        stops, angles, try_type_angles = frozenset({"{", ";"}), True, False
    else:
        stops, angles, try_type_angles = frozenset({"{", ";", ","}), False, True
    stop = find_token(tokens, q, stops | RUST_CLOSERS, angles=angles, try_type_angles=try_type_angles)
    if stop >= n or tokens[stop] in RUST_CLOSERS:
        return stop
    if tokens[stop] == "{":
        end = skip_group(tokens, stop)
        return skip_cfg_test_item(tokens, end + 1) if end < n and tokens[end] == "else" else end
    return stop + 1


def strip_cfg_test_tokens(tokens: Sequence[str]) -> list[str]:
    """Return a token stream with all ``#[cfg(test)]``-annotated items removed."""
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] == "#[":
            after_attrs, is_cfg_test = skip_rust_attrs(tokens, i)
            if is_cfg_test:
                i = skip_cfg_test_item(tokens, after_attrs)
            else:
                out.extend(tokens[i:after_attrs])
                i = after_attrs
            continue
        out.append(tokens[i])
        i += 1
    return out
