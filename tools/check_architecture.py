"""Verify Piper Loader's unified Rust + Python architecture manifest and render ARCHITECTURE.md.

Single stdlib-only tool driven by ``architecture.toml``:
- Closed-world ownership across ``src/piper_loader/``, ``src/*.rs``, and ``crates/piper-loader-core/src/``
- Default-deny, strictly acyclic layered DAG with automatic stale-edge ratcheting (Python + Rust)
- Python import/privacy walls (no deferred/dynamic imports, no private external imports/attrs)
- Structural ceilings: registered seams, inheritance depth, pure pass-through ban, ratcheted file LOC
- Deterministic ``ARCHITECTURE.md`` generation (``--write-doc`` / ``--check-doc``) and X-Ray (``--report``)
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePath

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "architecture.toml"

_BUILTIN_EXCEPTION_BASES = frozenset(
    {"BaseException", "Exception", "KeyError", "LookupError", "RuntimeError", "ValueError"}
)
_DATA_BASE_IDS = frozenset(
    {
        *(f"builtins:{b}" for b in _BUILTIN_EXCEPTION_BASES),
        "enum:Enum",
        "enum:IntEnum",
        "enum:StrEnum",
        "typing:NamedTuple",
        "typing:TypedDict",
        "typing_extensions:TypedDict",
    }
)
_DATACLASS_DECORATOR_IDS = frozenset({"dataclasses:dataclass"})
_PROTOCOL_IDS = frozenset({"typing:Protocol", "typing_extensions:Protocol"})
_SEAM_BASE_IDS = _PROTOCOL_IDS | frozenset({"abc:ABC"})
_SEAM_METACLASS_IDS = frozenset({"abc:ABCMeta"})
_RUST_CHAR_LITERAL_RE = re.compile(r"b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'")
_RUST_CFG_TEST_RE = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_RUST_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RUST_INLINE_MOD_RE = re.compile(r"mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{")
_RUST_CRATE_OR_SUPER_RE = re.compile(r"(crate|super)\s*::")
_RUST_ROOT_USE_RE = re.compile(
    r"\b(?:pub(?:\([^)]*\))?\s+)?use\s+(?:(?:crate|self)\s*::\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*::"
)
_RUST_SEMI_ITEM_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?(?:use|static|type|const(?!\s+(?:unsafe\s+)?fn\b))\b")

_SCHEMA_KEYS = {
    "root": frozenset(
        {
            "doc_path",
            "python_root",
            "rust_core_root",
            "rust_ffi_root",
            "layers",
            "metrics",
            "policy",
            "seams",
            "components",
            "debt",
        }
    ),
    "layers": frozenset({"order"}),
    "metrics": frozenset(
        {
            "max_components",
            "max_diagram_edges",
            "max_import_chain_depth",
            "max_behavioral_inheritance_depth",
            "max_file_loc",
        }
    ),
    "policy": frozenset({"forbidden_external_private_prefixes", "passthrough_exempt_targets"}),
    "seams": frozenset({"registered"}),
    "component": frozenset({"path", "paths", "layer", "tier", "owns", "deps"}),
    "debt": frozenset({"file_loc", "passthrough_callables"}),
}


def _norm(path_str: str) -> str:
    return path_str.strip("/")


def _check_keys(section: str, data: dict[str, object], schema: str) -> None:
    if unknown := sorted(set(data) - _SCHEMA_KEYS[schema]):
        raise ValueError(f"architecture.toml [{section}]: unknown keys {unknown}")


def _as_table(section: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"architecture.toml [{section}]: expected a table")
    out: dict[str, object] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise ValueError(f"architecture.toml [{section}]: non-string key {k!r}")
        out[k] = v
    return out


def _as_str(section: str, key: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"architecture.toml [{section}]: '{key}' must be a string")
    return value


def _as_str_list(section: str, key: str, value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"architecture.toml [{section}]: '{key}' must be a list of strings")
    return tuple(value)


def _as_int(section: str, key: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"architecture.toml [{section}]: '{key}' must be an int")
    return value


@dataclass(frozen=True)
class Component:
    name: str
    layer: str
    tier: int
    owns: str
    paths: tuple[str, ...]
    deps: frozenset[str]


@dataclass(frozen=True)
class Manifest:
    doc_path: str
    python_root: str
    rust_core_root: str
    rust_ffi_root: str
    layers: tuple[str, ...]
    max_components: int
    max_diagram_edges: int
    max_import_chain_depth: int
    max_behavioral_inheritance_depth: int
    max_file_loc: int
    forbidden_external_private_prefixes: frozenset[str]
    passthrough_exempt_targets: frozenset[str]
    registered_seams: frozenset[str]
    components: dict[str, Component]
    debt_file_loc: dict[str, int]
    debt_passthrough_callables: frozenset[str]

    @property
    def layer_rank(self) -> dict[str, int]:
        return {layer: idx for idx, layer in enumerate(self.layers)}


@dataclass(frozen=True)
class ClassInfo:
    module: str
    qualname: str
    base_ids: tuple[str, ...]
    metaclass_id: str | None
    decorator_ids: tuple[str, ...]

    @property
    def seam_id(self) -> str:
        return f"{self.module}:{self.qualname}"

    @property
    def is_protocol(self) -> bool:
        return any(b in _PROTOCOL_IDS for b in self.base_ids)

    @property
    def is_seam(self) -> bool:
        return any(b in _SEAM_BASE_IDS for b in self.base_ids) or self.metaclass_id in _SEAM_METACLASS_IDS


@dataclass(frozen=True)
class ArchitectureAnalysis:
    """Result returned by :func:`analyze_architecture` for CI, doc rendering, and X-Ray."""

    manifest: Manifest
    file_to_comp: dict[str, str]
    file_locs: dict[str, int]
    comp_edges: dict[str, set[str]]
    reduced_edges: dict[str, set[str]]
    longest_chain: tuple[str, ...]
    violations: tuple[str, ...]


def _parse_component(name: str, cfg_obj: object) -> Component:
    section = f"components.{name}"
    cfg = _as_table(section, cfg_obj)
    _check_keys(section, cfg, "component")
    has_path, has_paths = "path" in cfg, "paths" in cfg
    if has_path == has_paths:
        raise ValueError(f"architecture.toml [{section}]: set exactly one of 'path' or 'paths'")
    if has_path:
        paths = (_norm(_as_str(section, "path", cfg["path"])),)
    else:
        paths = tuple(_norm(p) for p in _as_str_list(section, "paths", cfg["paths"]))
        if not paths:
            raise ValueError(f"architecture.toml [{section}]: 'paths' cannot be empty")
    tier = _as_int(section, "tier", cfg.get("tier"))
    if tier not in {1, 2, 3}:
        raise ValueError(f"architecture.toml [{section}]: 'tier' must be 1, 2, or 3")
    return Component(
        name=name,
        layer=_as_str(section, "layer", cfg.get("layer")),
        tier=tier,
        owns=_as_str(section, "owns", cfg.get("owns")),
        paths=paths,
        deps=frozenset(_as_str_list(section, "deps", cfg.get("deps"))),
    )


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    """Load and strictly validate ``architecture.toml``."""
    raw = _as_table("root", tomllib.loads(path.read_text(encoding="utf-8")))
    _check_keys("root", raw, "root")
    layers_tbl = _as_table("layers", raw.get("layers"))
    _check_keys("layers", layers_tbl, "layers")
    layers = _as_str_list("layers", "order", layers_tbl.get("order"))
    if len(layers) != len(set(layers)):
        raise ValueError("architecture.toml [layers]: 'order' contains duplicate layer names")
    metrics_tbl = _as_table("metrics", raw.get("metrics"))
    _check_keys("metrics", metrics_tbl, "metrics")
    policy_tbl = _as_table("policy", raw.get("policy", {}))
    _check_keys("policy", policy_tbl, "policy")
    seams_tbl = _as_table("seams", raw.get("seams", {}))
    _check_keys("seams", seams_tbl, "seams")
    debt_tbl = _as_table("debt", raw.get("debt", {}))
    _check_keys("debt", debt_tbl, "debt")

    comps_tbl = _as_table("components", raw.get("components", {}))
    components = {name: _parse_component(name, cfg) for name, cfg in comps_tbl.items()}
    file_loc_raw = _as_table("debt.file_loc", debt_tbl.get("file_loc", {}))
    debt_file_loc = {_norm(k): _as_int("debt.file_loc", k, v) for k, v in file_loc_raw.items()}

    return Manifest(
        doc_path=_norm(_as_str("root", "doc_path", raw.get("doc_path"))),
        python_root=_norm(_as_str("root", "python_root", raw.get("python_root"))),
        rust_core_root=_norm(_as_str("root", "rust_core_root", raw.get("rust_core_root"))),
        rust_ffi_root=_norm(_as_str("root", "rust_ffi_root", raw.get("rust_ffi_root"))),
        layers=layers,
        max_components=_as_int("metrics", "max_components", metrics_tbl.get("max_components")),
        max_diagram_edges=_as_int("metrics", "max_diagram_edges", metrics_tbl.get("max_diagram_edges")),
        max_import_chain_depth=_as_int(
            "metrics", "max_import_chain_depth", metrics_tbl.get("max_import_chain_depth")
        ),
        max_behavioral_inheritance_depth=_as_int(
            "metrics",
            "max_behavioral_inheritance_depth",
            metrics_tbl.get("max_behavioral_inheritance_depth"),
        ),
        max_file_loc=_as_int("metrics", "max_file_loc", metrics_tbl.get("max_file_loc")),
        forbidden_external_private_prefixes=frozenset(
            _as_str_list(
                "policy",
                "forbidden_external_private_prefixes",
                policy_tbl.get("forbidden_external_private_prefixes"),
            )
        ),
        passthrough_exempt_targets=frozenset(
            _as_str_list("policy", "passthrough_exempt_targets", policy_tbl.get("passthrough_exempt_targets"))
        ),
        registered_seams=frozenset(_as_str_list("seams", "registered", seams_tbl.get("registered"))),
        components=components,
        debt_file_loc=debt_file_loc,
        debt_passthrough_callables=frozenset(
            _as_str_list("debt", "passthrough_callables", debt_tbl.get("passthrough_callables"))
        ),
    )


# --- Graph primitives ---------------------------------------------------------


def _find_cycles(edges: dict[str, set[str]]) -> list[str]:
    visiting: set[str] = set()
    visited: set[str] = set()
    stack: list[str] = []
    cycles: list[str] = []

    def dfs(node: str) -> None:
        visiting.add(node)
        stack.append(node)
        for dep in sorted(edges.get(node, ())):
            if dep in visiting:
                cycles.append(" -> ".join([*stack[stack.index(dep) :], dep]))
            elif dep not in visited:
                dfs(dep)
        stack.pop()
        visiting.remove(node)
        visited.add(node)

    for node in sorted(edges):
        if node not in visited:
            dfs(node)
    return cycles


def _reachable(edges: dict[str, set[str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for node in edges:
        seen: set[str] = set()
        stack = list(edges.get(node, ()))
        while stack:
            if (curr := stack.pop()) not in seen:
                seen.add(curr)
                stack.extend(edges.get(curr, ()))
        out[node] = seen
    return out


def _longest_paths(edges: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    memo: dict[str, tuple[str, ...]] = {}
    visiting: set[str] = set()

    def walk(node: str) -> tuple[str, ...]:
        if node in memo:
            return memo[node]
        if node in visiting:
            return (node,)
        visiting.add(node)
        best: tuple[str, ...] = (node,)
        for dep in sorted(edges.get(node, ())):
            if len(cand := (node, *walk(dep))) > len(best):
                best = cand
        visiting.remove(node)
        memo[node] = best
        return best

    for node in sorted(edges):
        walk(node)
    return memo


def _transitive_reduction(edges: dict[str, set[str]]) -> dict[str, set[str]]:
    reach = _reachable(edges)
    return {
        src: {dst for dst in targets if not any(dst in reach.get(mid, ()) for mid in targets if mid != dst)}
        for src, targets in edges.items()
    }


# --- Rust lexical stripping & dependency extraction ---------------------------


def _skip_rust_block_comment(src: str, start: int) -> tuple[int, str]:
    depth = 1
    i = start + 2
    n = len(src)
    newlines = 0
    while i < n and depth > 0:
        if src[i : i + 2] == "/*":
            depth += 1
            i += 2
        elif src[i : i + 2] == "*/":
            depth -= 1
            i += 2
        else:
            if src[i] == "\n":
                newlines += 1
            i += 1
    return i, "\n" * newlines if newlines else " "


def _skip_rust_raw_string(src: str, start: int) -> tuple[int, str] | None:
    if start > 0 and (src[start - 1].isalnum() or src[start - 1] == "_"):
        return None
    j = start
    if src[j] in {"b", "c"}:
        j += 1
    if j >= len(src) or src[j] != "r":
        return None
    j += 1
    hashes = 0
    while j < len(src) and src[j] == "#":
        hashes += 1
        j += 1
    if j >= len(src) or src[j] != '"':
        return None
    end_marker = '"' + "#" * hashes
    end = src.find(end_marker, j + 1)
    if end == -1:
        return len(src), " "
    finish = end + len(end_marker)
    newlines = src.count("\n", start, finish)
    return finish, "\n" * newlines if newlines else " "


def _skip_rust_string(src: str, start: int) -> tuple[int, str]:
    i = start + 1
    n = len(src)
    while i < n:
        if src[i] == "\\" and i + 1 < n:
            i += 2
        elif src[i] == '"':
            i += 1
            break
        else:
            i += 1
    newlines = src.count("\n", start, i)
    return i, "\n" * newlines if newlines else " "


def _strip_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments and string/char literals with whitespace while preserving structure."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        two = src[i : i + 2]
        if two == "//":
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl
        elif two == "/*":
            i, repl = _skip_rust_block_comment(src, i)
            out.append(repl)
        elif src[i] in {"r", "b", "c"} and (raw := _skip_rust_raw_string(src, i)) is not None:
            i, repl = raw
            out.append(repl)
        elif src[i] == '"':
            i, repl = _skip_rust_string(src, i)
            out.append(repl)
        elif src[i] in {"'", "b"} and (cm := _RUST_CHAR_LITERAL_RE.match(src, i)) is not None:
            out.append(" ")
            i = cm.end()
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _skip_balanced(code: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i = start + 1
    n = len(code)
    while i < n and depth > 0:
        if code[i] == open_ch:
            depth += 1
        elif code[i] == close_ch:
            depth -= 1
        i += 1
    return i


def _skip_rust_item(code: str, start: int) -> int:
    i = start
    n = len(code)
    while i < n:
        while i < n and code[i].isspace():
            i += 1
        if code[i : i + 2] == "#[":
            i = _skip_balanced(code, i + 1, "[", "]")
        else:
            break
    ends_with_semi = _RUST_SEMI_ITEM_RE.match(code, i) is not None
    bracket_depth = 0
    while i < n:
        ch = code[i]
        if ch in {"(", "["}:
            bracket_depth += 1
        elif ch in {")", "]"} and bracket_depth > 0:
            bracket_depth -= 1
        elif bracket_depth == 0 and ch == ";":
            return i + 1
        elif bracket_depth == 0 and ch == "{":
            i = _skip_balanced(code, i, "{", "}")
            if not ends_with_semi:
                return i
            continue
        i += 1
    return n


def _strip_rust_cfg_test(code: str) -> str:
    """Remove items annotated with ``#[cfg(test)]`` (inline blocks or `;`-terminated decls)."""
    out: list[str] = []
    pos = 0
    for match in _RUST_CFG_TEST_RE.finditer(code):
        if match.start() < pos:
            continue
        out.append(code[pos : match.start()])
        pos = _skip_rust_item(code, match.end())
    out.append(code[pos:])
    return "".join(out)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _rust_module_path(rel_to_rust_root: PurePath) -> tuple[str, ...]:
    """Return crate-relative module segments for a `.rs` file (`lib.rs`/`mod.rs` map to parent)."""
    parts = list(rel_to_rust_root.parts)
    if parts[-1] == "mod.rs" or parts == ["lib.rs"]:
        parts.pop()
    else:
        parts[-1] = parts[-1].removesuffix(".rs")
    return tuple(parts)


def _expand_rust_path_group(tree: str, base: tuple[str, ...]) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for raw in _split_top_level_commas(tree):
        if part := raw.strip():
            paths, _ = _parse_rust_path_suffix(part, 0, base)
            out |= paths
    return out


def _parse_rust_path_suffix(code: str, pos: int, base: tuple[str, ...]) -> tuple[set[tuple[str, ...]], int]:
    """Parse Rust path segments or a `{...}` use-tree immediately following `::`."""
    n = len(code)
    i = pos
    cur = base
    while True:
        while i < n and code[i].isspace():
            i += 1
        if i >= n:
            return ({cur} if cur else set()), i
        if code[i] == "{":
            end = _skip_balanced(code, i, "{", "}")
            return _expand_rust_path_group(code[i + 1 : end - 1], cur), end
        if code[i] == "*":
            return ({cur} if cur else set()), i + 1
        ident = _RUST_IDENT_RE.match(code, i)
        if ident is None:
            return ({cur} if cur else set()), i
        seg = ident.group(0)
        i = ident.end()
        if seg == "super":
            if not cur:
                return set(), i
            cur = cur[:-1]
        elif seg != "self":
            cur = (*cur, seg)
        j = i
        while j < n and code[j].isspace():
            j += 1
        if code[j : j + 2] == "::":
            i = j + 2
            continue
        return ({cur} if cur else set()), i


def _is_rust_word_start(code: str, i: int) -> bool:
    return i == 0 or not (code[i - 1].isalnum() or code[i - 1] in "_#")


def _preceded_by_path_sep(code: str, i: int) -> bool:
    j = i
    while j > 0 and code[j - 1].isspace():
        j -= 1
    return j >= 2 and code[j - 2 : j] == "::"


def _extract_rust_crate_paths(code: str, file_mod_path: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Resolve all `crate::...` and `super::...` references into crate-relative segment tuples."""
    out: set[tuple[str, ...]] = set()
    brace_depth = 0
    inline_mods: list[tuple[int, str]] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "{":
            brace_depth += 1
            i += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            while inline_mods and inline_mods[-1][0] >= brace_depth:
                inline_mods.pop()
            i += 1
        elif ch == "m" and _is_rust_word_start(code, i) and (mm := _RUST_INLINE_MOD_RE.match(code, i)) is not None:
            inline_mods.append((brace_depth, mm.group(1)))
            brace_depth += 1
            i = mm.end()
        elif (
            ch in {"c", "s"}
            and _is_rust_word_start(code, i)
            and not _preceded_by_path_sep(code, i)
            and (pm := _RUST_CRATE_OR_SUPER_RE.match(code, i)) is not None
        ):
            if pm.group(1) == "crate":
                base: tuple[str, ...] = ()
            else:
                cur_mod = (*file_mod_path, *(name for _, name in inline_mods))
                if not cur_mod:
                    i = pm.end()
                    continue
                base = cur_mod[:-1]
            paths, i = _parse_rust_path_suffix(code, pm.end(), base)
            out |= paths
        else:
            i += 1
    return out


def _extract_rust_external_paths(code: str, crate_name: str) -> set[tuple[str, ...]]:
    """Resolve all `<crate_name>::...` path references into segment tuples."""
    out: set[tuple[str, ...]] = set()
    pat = re.compile(rf"\b{re.escape(crate_name)}\s*::")
    i = 0
    for match in pat.finditer(code):
        if match.start() < i:
            continue
        paths, i = _parse_rust_path_suffix(code, match.end(), ())
        out |= paths
    return out


def _find_rust_stmt_end(code: str, start: int) -> int:
    i = start
    n = len(code)
    while i < n:
        if code[i] == "{":
            i = _skip_balanced(code, i, "{", "}")
        elif code[i] == ";":
            return i
        else:
            i += 1
    return n


def _extract_rust_export_leaf(item: str, parent_seg: str) -> set[str]:
    text = item.strip()
    if not text:
        return set()
    if "{" in text:
        brace = text.index("{")
        prefix = text[:brace].rstrip(" :\t\r\n")
        sub_parent = prefix.rsplit("::", 1)[-1].strip() if prefix else parent_seg
        end = _skip_balanced(text, brace, "{", "}")
        out: set[str] = set()
        for part in _split_top_level_commas(text[brace + 1 : end - 1]):
            out |= _extract_rust_export_leaf(part, sub_parent)
        return out
    alias_parts = re.split(r"\bas\b", text, maxsplit=1)
    if len(alias_parts) == 2:
        alias = alias_parts[1].strip()
        return {alias} if alias.isidentifier() and alias != "_" else set()
    leaf = text.rsplit("::", 1)[-1].strip()
    if leaf == "self":
        return {parent_seg} if parent_seg.isidentifier() else set()
    return {leaf} if leaf.isidentifier() else set()


def _parse_rust_crate_exports(crate_lib: Path) -> tuple[set[str], dict[str, str]]:
    """Return ``(declared_mods, {exported_symbol: owning_mod})`` from crate root ``lib.rs``."""
    code = _strip_rust_cfg_test(_strip_rust_comments_and_strings(crate_lib.read_text(encoding="utf-8")))
    declared_mods = set(re.findall(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", code))
    sym_to_mod: dict[str, str] = {}
    for match in _RUST_ROOT_USE_RE.finditer(code):
        mod_name = match.group(1)
        if mod_name not in declared_mods:
            continue
        body = code[match.end() : _find_rust_stmt_end(code, match.end())]
        for sym in _extract_rust_export_leaf(body, mod_name):
            sym_to_mod[sym] = mod_name
    return declared_mods, sym_to_mod


# --- Python AST analysis ------------------------------------------------------


def _resolve_symbol(expr: str, bindings: dict[str, str], module: str) -> str:
    if expr in bindings:
        return bindings[expr]
    if "." not in expr:
        return f"builtins:{expr}" if expr in _BUILTIN_EXCEPTION_BASES else f"{module}:{expr}"
    head, tail = expr.split(".", 1)
    if head not in bindings:
        return f"{module}:{expr}"
    target = bindings[head]
    if ":" in target:
        return f"{target.replace(':', '.')}:{tail}"
    if "." in tail:
        sub, attr = tail.rsplit(".", 1)
        return f"{target}.{sub}:{attr}"
    return f"{target}:{tail}"


def _bind_python_import(node: ast.Import | ast.ImportFrom, bindings: dict[str, str], pkg_parts: list[str]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            bindings[alias.asname or top] = alias.name if alias.asname else top
        return
    target: str | None = None
    if node.level > 0:
        if (up := node.level - 1) < len(pkg_parts):
            base = pkg_parts[: len(pkg_parts) - up]
            target = ".".join([*base, *([node.module] if node.module else [])])
    elif node.module:
        target = node.module
    if target is not None:
        for alias in node.names:
            if alias.name != "*":
                bindings[alias.asname or alias.name] = f"{target}:{alias.name}"


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _attr_chain(node: ast.Attribute) -> tuple[str, ...] | None:
    parts = [node.attr]
    cur: ast.expr = node.value
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    return None


def _extract_passthrough_call(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.Call | None:
    if (
        fn.decorator_list
        or (fn.name.startswith("__") and fn.name.endswith("__"))
        or fn.args.defaults
        or any(d is not None for d in fn.args.kw_defaults)
    ):
        return None
    body = _strip_docstring(fn.body)
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
        return None
    expr = body[0].value
    if isinstance(fn, ast.AsyncFunctionDef):
        if not isinstance(expr, ast.Await):
            return None
        expr = expr.value
    return expr if isinstance(expr, ast.Call) else None


def _args_match_passthrough(
    expr: ast.Call,
    pos_params: list[str],
    vararg: str | None,
    kwonly: set[str],
    kwarg: str | None,
) -> bool:
    call_pos = expr.args
    if vararg:
        if not (
            call_pos
            and isinstance(call_pos[-1], ast.Starred)
            and isinstance(call_pos[-1].value, ast.Name)
            and call_pos[-1].value.id == vararg
        ):
            return False
        call_pos = call_pos[:-1]
    if len(call_pos) != len(pos_params) or any(
        not (isinstance(arg, ast.Name) and arg.id == param) for arg, param in zip(call_pos, pos_params, strict=True)
    ):
        return False

    seen_kw: set[str] = set()
    saw_kwarg = False
    for kw in expr.keywords:
        if kw.arg is None:
            if kwarg is None or saw_kwarg or not (isinstance(kw.value, ast.Name) and kw.value.id == kwarg):
                return False
            saw_kwarg = True
        elif kw.arg in kwonly and kw.arg not in seen_kw and isinstance(kw.value, ast.Name) and kw.value.id == kw.arg:
            seen_kw.add(kw.arg)
        else:
            return False
    return seen_kw == kwonly and saw_kwarg == (kwarg is not None)


def _is_pure_passthrough(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool) -> str | None:
    """Return target call expression if ``fn`` is a zero-logic eta-reducible pass-through."""
    expr = _extract_passthrough_call(fn)
    if expr is None:
        return None
    chain = _attr_chain(expr.func) if isinstance(expr.func, ast.Attribute) else None
    is_self_proxy = is_method and bool(chain) and len(chain) >= 3 and chain[0] == "self"
    target_root = expr.func.id if isinstance(expr.func, ast.Name) else (chain[0] if chain else None)
    is_simple_fn = not is_method and target_root is not None
    if not (is_self_proxy or is_simple_fn):
        return None

    pos_params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
    if is_method:
        if not pos_params or pos_params[0] != "self":
            return None
        pos_params = pos_params[1:]
    vararg = fn.args.vararg.arg if fn.args.vararg else None
    kwonly = {a.arg for a in fn.args.kwonlyargs}
    kwarg = fn.args.kwarg.arg if fn.args.kwarg else None
    if is_simple_fn and target_root in {*pos_params, *kwonly, vararg, kwarg}:
        return None
    if not _args_match_passthrough(expr, pos_params, vararg, kwonly, kwarg):
        return None
    return ast.unparse(expr.func)


def _root_expr_name(node: ast.expr) -> str | None:
    cur: ast.expr = node
    while True:
        if isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        elif isinstance(cur, ast.Call):
            cur = cur.func
        else:
            break
    return cur.id if isinstance(cur, ast.Name) else None


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_private_non_dunder(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_importlib_mod(name: str) -> bool:
    return name == "importlib" or name.startswith("importlib.")


_PRIVATE_EXT_HINT = "use public APIs; private external internals are banned"
_DYNAMIC_IMPORT_HINT = "use static top-level imports"


def _check_external_import(
    rel_posix: str,
    lineno: int,
    imported_mod: str,
    names: list[str],
    forbidden: frozenset[str],
    violations: list[str],
) -> None:
    parts = imported_mod.split(".")
    if parts[0] not in forbidden:
        return
    if any(seg.startswith("_") for seg in parts[1:]):
        violations.append(
            f"{rel_posix}:{lineno}: private external module import {imported_mod!r} ({_PRIVATE_EXT_HINT})"
        )
    for sym in names:
        if sym.startswith("_"):
            violations.append(
                f"{rel_posix}:{lineno}: private symbol {sym!r} imported from {imported_mod!r} ({_PRIVATE_EXT_HINT})"
            )


def _record_py_internal(
    rel_posix: str,
    lineno: int,
    targets: list[str],
    known_py_keys: set[str],
    target_keys: set[str],
    violations: list[str],
    submodules: tuple[str, ...] = (),
) -> None:
    for target in targets:
        if target in known_py_keys:
            target_keys.add(target)
        elif (init_key := f"{target}/__init__") in known_py_keys:
            target_keys.add(init_key)
            for name in submodules:
                if (sub_key := f"{target}/{name}") in known_py_keys:
                    target_keys.add(sub_key)
                elif (sub_init := f"{sub_key}/__init__") in known_py_keys:
                    target_keys.add(sub_init)
        else:
            violations.append(f"{rel_posix}:{lineno}: unknown internal import {target!r}")


def _process_py_import_from(
    rel_posix: str,
    mod_key: str,
    pkg_name: str,
    node: ast.ImportFrom,
    forbidden: frozenset[str],
    known_py_keys: set[str],
    external_bindings: dict[str, str],
    target_keys: set[str],
    violations: list[str],
) -> None:
    names = [a.name for a in node.names]
    if node.level > 0:
        mod_pkg = mod_key.split("/")[:-1]
        up = node.level - 1
        if up > len(mod_pkg):
            violations.append(f"{rel_posix}:{node.lineno}: relative import escapes package")
            return
        base = mod_pkg[: len(mod_pkg) - up]
        targets = (
            ["/".join((*base, *node.module.split(".")))] if node.module else ["/".join((*base, n)) for n in names]
        )
        submodules = tuple(n for n in names if n != "*") if node.module else ()
        _record_py_internal(rel_posix, node.lineno, targets, known_py_keys, target_keys, violations, submodules)
    elif node.module and (node.module == pkg_name or node.module.startswith(f"{pkg_name}.")):
        parts = node.module.split(".")
        targets = ["/".join(parts[1:])] if len(parts) > 1 else names
        submodules = tuple(n for n in names if n != "*") if len(parts) > 1 else ()
        _record_py_internal(rel_posix, node.lineno, targets, known_py_keys, target_keys, violations, submodules)
    elif node.module:
        if _is_importlib_mod(node.module):
            violations.append(
                f"{rel_posix}:{node.lineno}: disallowed dynamic import {node.module!r} ({_DYNAMIC_IMPORT_HINT})"
            )
        if node.module.split(".", 1)[0] in forbidden:
            for alias in node.names:
                if alias.name != "*":
                    external_bindings[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        _check_external_import(rel_posix, node.lineno, node.module, names, forbidden, violations)


def _process_py_import(
    rel_posix: str,
    pkg_name: str,
    node: ast.Import,
    forbidden: frozenset[str],
    known_py_keys: set[str],
    external_bindings: dict[str, str],
    target_keys: set[str],
    violations: list[str],
) -> None:
    for alias in node.names:
        if _is_importlib_mod(alias.name):
            violations.append(
                f"{rel_posix}:{node.lineno}: disallowed dynamic import {alias.name!r} ({_DYNAMIC_IMPORT_HINT})"
            )
        elif alias.name == pkg_name or alias.name.startswith(f"{pkg_name}."):
            parts = alias.name.split(".")
            target = "/".join(parts[1:]) if len(parts) > 1 else "__init__"
            _record_py_internal(rel_posix, node.lineno, [target], known_py_keys, target_keys, violations)
        else:
            top = alias.name.split(".", 1)[0]
            if top in forbidden:
                external_bindings[alias.asname or top] = alias.name if alias.asname else top
            _check_external_import(rel_posix, node.lineno, alias.name, [], forbidden, violations)


def _check_private_external_attrs(
    rel_posix: str,
    tree: ast.Module,
    external_bindings: dict[str, str],
    violations: list[str],
) -> None:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and _is_private_non_dunder(node.attr)
            and (root := _root_expr_name(node.value)) in external_bindings
        ):
            violations.append(
                f"{rel_posix}:{node.lineno}: private external attribute access "
                f"{external_bindings[root]}.{node.attr!r} ({_PRIVATE_EXT_HINT})"
            )
        elif (
            isinstance(node, ast.Call)
            and _call_name(node.func) in {"getattr", "hasattr"}
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _is_private_non_dunder(node.args[1].value)
            and (root := _root_expr_name(node.args[0])) in external_bindings
        ):
            violations.append(
                f"{rel_posix}:{node.lineno}: private external attribute access via "
                f"{_call_name(node.func)}({external_bindings[root]}, {node.args[1].value!r}) ({_PRIVATE_EXT_HINT})"
            )


def _collect_classes_and_passthroughs(
    stmts: list[ast.stmt],
    mod_name: str,
    bindings: dict[str, str],
    prefix: tuple[str, ...],
    classes: list[ClassInfo],
    passthroughs: dict[str, str],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef):
            meta_expr = next((ast.unparse(kw.value).strip() for kw in stmt.keywords if kw.arg == "metaclass"), None)
            classes.append(
                ClassInfo(
                    module=mod_name,
                    qualname=".".join((*prefix, stmt.name)),
                    base_ids=tuple(
                        _resolve_symbol(ast.unparse(b).split("[", 1)[0].strip(), bindings, mod_name)
                        for b in stmt.bases
                    ),
                    metaclass_id=_resolve_symbol(meta_expr, bindings, mod_name) if meta_expr is not None else None,
                    decorator_ids=tuple(
                        _resolve_symbol(ast.unparse(d).split("(", 1)[0].strip(), bindings, mod_name)
                        for d in stmt.decorator_list
                    ),
                )
            )
            _collect_classes_and_passthroughs(
                stmt.body, mod_name, bindings, (*prefix, stmt.name), classes, passthroughs
            )
            if not prefix:
                for item in stmt.body:
                    if (
                        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and (pt := _is_pure_passthrough(item, is_method=True)) is not None
                    ):
                        passthroughs[f"{mod_name}:{stmt.name}.{item.name}"] = pt
        elif (
            not prefix
            and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (pt := _is_pure_passthrough(stmt, is_method=False)) is not None
        ):
            passthroughs[f"{mod_name}:{stmt.name}"] = pt


def _check_python_module(
    rel_posix: str,
    mod_key: str,
    pkg_name: str,
    source: str,
    manifest: Manifest,
    known_py_keys: set[str],
    violations: list[str],
) -> tuple[set[str], list[ClassInfo], dict[str, str]]:
    """Analyze one Python file; return ``(target_mod_keys, classes, passthroughs)``."""
    tree = ast.parse(source, filename=rel_posix)
    is_init = mod_key == "__init__" or mod_key.endswith("/__init__")
    if mod_key == "__init__":
        mod_name = pkg_name
    elif mod_key.endswith("/__init__"):
        mod_name = f"{pkg_name}.{mod_key.removesuffix('/__init__').replace('/', '.')}"
    else:
        mod_name = f"{pkg_name}.{mod_key.replace('/', '.')}"
    pkg_parts = mod_name.split(".") if is_init else mod_name.rsplit(".", 1)[0].split(".")
    top_level_imports = {id(stmt) for stmt in tree.body if isinstance(stmt, (ast.Import, ast.ImportFrom))}

    bindings: dict[str, str] = {}
    external_bindings: dict[str, str] = {}
    target_keys: set[str] = set()
    classes: list[ClassInfo] = []
    passthroughs: dict[str, str] = {}
    forbidden = manifest.forbidden_external_private_prefixes

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if id(node) not in top_level_imports:
                violations.append(
                    f"{rel_posix}:{node.lineno}: deferred non-top-level import (move import to module top level)"
                )
            _bind_python_import(node, bindings, pkg_parts)
            _process_py_import_from(
                rel_posix,
                mod_key,
                pkg_name,
                node,
                forbidden,
                known_py_keys,
                external_bindings,
                target_keys,
                violations,
            )
        elif isinstance(node, ast.Import):
            if id(node) not in top_level_imports:
                violations.append(
                    f"{rel_posix}:{node.lineno}: deferred non-top-level import (move import to module top level)"
                )
            _bind_python_import(node, bindings, pkg_parts)
            _process_py_import(
                rel_posix, pkg_name, node, forbidden, known_py_keys, external_bindings, target_keys, violations
            )
        elif (isinstance(node, ast.Name) and node.id == "__import__") or (
            isinstance(node, ast.Attribute) and node.attr in {"__import__", "import_module"}
        ):
            violations.append(f"{rel_posix}:{node.lineno}: disallowed dynamic import ({_DYNAMIC_IMPORT_HINT})")

    _check_private_external_attrs(rel_posix, tree, external_bindings, violations)
    _collect_classes_and_passthroughs(tree.body, mod_name, bindings, (), classes, passthroughs)
    return target_keys, classes, passthroughs


def _compute_behavioral_inheritance(classes: list[ClassInfo]) -> dict[str, int]:
    by_id = {cls.seam_id: cls for cls in classes}
    bases = {cid: tuple(b for b in cls.base_ids if b in by_id) for cid, cls in by_id.items()}
    is_data = {
        cid: any(d in _DATACLASS_DECORATOR_IDS for d in cls.decorator_ids)
        or any(b in _DATA_BASE_IDS for b in cls.base_ids)
        for cid, cls in by_id.items()
    }
    changed = True
    while changed:
        changed = False
        for cid, bids in bases.items():
            if not is_data[cid] and any(is_data[b] for b in bids):
                is_data[cid] = True
                changed = True

    def depth(cid: str, seen: frozenset[str] = frozenset()) -> int:
        if cid in seen:
            return 0
        parents = [b for b in bases[cid] if not by_id[b].is_protocol]
        return 0 if not parents else 1 + max(depth(b, seen | {cid}) for b in parents)

    return {cid: depth(cid) for cid, cls in by_id.items() if not is_data[cid] and not cls.is_protocol}


def _is_exempt_passthrough(target: str, exempt_prefixes: frozenset[str]) -> bool:
    return any(target == p or target.startswith(f"{p}.") for p in exempt_prefixes)


# --- Unified analysis ---------------------------------------------------------


def _is_rust_test_path(rel: PurePath) -> bool:
    return rel.name == "tests.rs" or "tests" in rel.parts[:-1]


def _discover_rust_crate(crate_dir: Path, *, include_lib: bool) -> list[Path]:
    if not crate_dir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(crate_dir.rglob("*.rs")):
        rel = p.relative_to(crate_dir)
        if (include_lib or rel.as_posix() != "lib.rs") and not _is_rust_test_path(rel):
            out.append(p)
    return out


def _discover_source_files(manifest: Manifest, repo_root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    py_dir = repo_root / manifest.python_root
    py_files = sorted((*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi")))
    ffi_files = _discover_rust_crate(repo_root / manifest.rust_ffi_root, include_lib=True)
    core_files = _discover_rust_crate(repo_root / manifest.rust_core_root, include_lib=False)
    return py_files, ffi_files, core_files


def _validate_manifest_structure(manifest: Manifest, repo_root: Path, violations: list[str]) -> dict[str, set[str]]:
    if not (repo_root / manifest.python_root).is_dir():
        violations.append(f"manifest: python_root missing: {manifest.python_root}")
    for key, rel_root in (("rust_core_root", manifest.rust_core_root), ("rust_ffi_root", manifest.rust_ffi_root)):
        root_dir = repo_root / rel_root
        if not root_dir.is_dir():
            violations.append(f"manifest: {key} missing: {rel_root}")
        elif not (root_dir / "lib.rs").is_file():
            violations.append(f"manifest: {key} missing lib.rs: {rel_root}/lib.rs")
    layer_rank = manifest.layer_rank
    for cname, comp in sorted(manifest.components.items()):
        if comp.layer not in layer_rank:
            violations.append(f"manifest: component '{cname}' uses unknown layer '{comp.layer}'")
        for spec in comp.paths:
            if not (repo_root / spec).exists():
                violations.append(f"manifest: component '{cname}' path missing: {spec}")
        for dep in sorted(comp.deps):
            if dep not in manifest.components:
                violations.append(f"manifest: component '{cname}': unknown dependency '{dep}'")
            elif (
                comp.layer in layer_rank
                and manifest.components[dep].layer in layer_rank
                and layer_rank[comp.layer] > layer_rank[manifest.components[dep].layer]
            ):
                violations.append(
                    f"manifest: upward layer dependency {cname} ({comp.layer}) -> "
                    f"{dep} ({manifest.components[dep].layer})"
                )
    declared_edges = {c: {d for d in comp.deps if d in manifest.components} for c, comp in manifest.components.items()}
    for cycle in _find_cycles(declared_edges):
        violations.append(f"manifest: cyclic declared component dependency: {cycle}")
    return declared_edges


def _map_files_and_check_locs(
    manifest: Manifest,
    repo_root: Path,
    files: list[Path],
    violations: list[str],
) -> tuple[dict[str, str], dict[str, int]]:
    file_to_comp: dict[str, str] = {}
    file_locs: dict[str, int] = {}
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        matched = [
            name
            for name, comp in manifest.components.items()
            if any(rel == p or rel.startswith(f"{p}/") for p in comp.paths)
        ]
        if not matched:
            violations.append(f"unregistered source file (add to architecture.toml): {rel}")
        elif len(matched) > 1:
            violations.append(f"ambiguous ownership for {rel}: matched {sorted(matched)}")
        else:
            file_to_comp[rel] = matched[0]
        file_locs[rel] = len(path.read_text(encoding="utf-8").splitlines())

    owned_comps = set(file_to_comp.values())
    for cname in sorted(set(manifest.components) - owned_comps):
        violations.append(f"manifest: component '{cname}' matches zero production source files")

    for rel, loc in sorted(file_locs.items()):
        limit = manifest.debt_file_loc.get(rel, manifest.max_file_loc)
        if loc > limit:
            violations.append(
                f"max_file_loc exceeded ({loc} > {limit}): {rel} (split into focused modules <= {limit} LOC)"
            )
    for rel, recorded in sorted(manifest.debt_file_loc.items()):
        actual = file_locs.get(rel)
        if actual is None:
            violations.append(
                f"manifest: stale [debt.file_loc] missing file '{rel}' (remove from architecture.toml)"
            )
        elif actual <= manifest.max_file_loc:
            violations.append(
                f"manifest: stale [debt.file_loc] '{rel}' ({actual} <= {manifest.max_file_loc}) "
                "(remove from architecture.toml)"
            )
        elif recorded <= manifest.max_file_loc:
            violations.append(
                f"manifest: redundant [debt.file_loc] '{rel}' (cap {recorded} <= {manifest.max_file_loc}) "
                "(remove from architecture.toml)"
            )
    return file_to_comp, file_locs


def _check_rust_sibling_cycles(
    comp_name: str,
    mod_refs: list[tuple[tuple[str, ...], set[tuple[str, ...]]]],
    violations: list[str],
) -> None:
    """Reject mutual sibling cycles at every submodule nesting depth inside a Rust component."""
    children_by_parent: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for mod_path, _ in mod_refs:
        for depth in range(len(mod_path)):
            children_by_parent[mod_path[:depth]].add(mod_path[depth])

    for parent, children in sorted(children_by_parent.items()):
        if len(children) < 2:
            continue
        depth = len(parent)
        sib_edges: dict[str, set[str]] = {c: set() for c in children}
        for mod_path, refs in mod_refs:
            if len(mod_path) <= depth or mod_path[:depth] != parent:
                continue
            src_sib = mod_path[depth]
            for ref in refs:
                if len(ref) > depth and ref[:depth] == parent:
                    dst_sib = ref[depth]
                    if dst_sib in children and dst_sib != src_sib:
                        sib_edges[src_sib].add(dst_sib)
        for cycle in _find_cycles(sib_edges):
            parent_mod = "::".join(parent) if parent else comp_name
            violations.append(
                f"cyclic internal Rust submodule dependency in '{comp_name}' ({parent_mod}): {cycle} "
                "(break sibling cycle into a 1-way DAG)"
            )


def _record_comp_edge(
    manifest: Manifest,
    comp_edges: dict[str, set[str]],
    src_name: str,
    dst_name: str,
    rel: str,
    violations: list[str],
) -> None:
    if dst_name == src_name:
        return
    comp_edges[src_name].add(dst_name)
    src_comp = manifest.components[src_name]
    dst_comp = manifest.components[dst_name]
    if dst_name not in src_comp.deps:
        violations.append(
            f"disallowed dependency {src_name} -> {dst_name}: {rel} "
            f"(remove edge or declare '{dst_name}' in [components.{src_name}].deps if legal)"
        )
    layer_rank = manifest.layer_rank
    if (
        src_comp.layer in layer_rank
        and dst_comp.layer in layer_rank
        and layer_rank[src_comp.layer] > layer_rank[dst_comp.layer]
    ):
        violations.append(
            f"upward layer dependency {src_name} ({src_comp.layer}) -> {dst_name} ({dst_comp.layer}): {rel} "
            "(dependencies must flow top-to-bottom per [layers].order)"
        )


def _check_declared_rust_mods(
    lib_file: Path,
    known_mods: set[str],
    repo_root: Path,
    violations: list[str],
) -> dict[str, str]:
    if not lib_file.is_file():
        return {}
    declared_mods, sym_to_mod = _parse_rust_crate_exports(lib_file)
    rel_lib = lib_file.relative_to(repo_root).as_posix()
    for mod in sorted(declared_mods - known_mods):
        violations.append(f"unregistered Rust module declared in {rel_lib}: {mod}")
    return sym_to_mod


def _analyze_rust_files(
    manifest: Manifest,
    repo_root: Path,
    ffi_files: list[Path],
    core_files: list[Path],
    file_to_comp: dict[str, str],
    comp_edges: dict[str, set[str]],
    violations: list[str],
) -> None:
    core_dir = repo_root / manifest.rust_core_root
    ffi_dir = repo_root / manifest.rust_ffi_root
    rust_mod_to_comp = {
        p.relative_to(core_dir).parts[0].removesuffix(".rs"): owner
        for p in core_files
        if (owner := file_to_comp.get(p.relative_to(repo_root).as_posix())) is not None
    }
    ffi_mods = {
        p.relative_to(ffi_dir).parts[0].removesuffix(".rs")
        for p in ffi_files
        if p.relative_to(ffi_dir).as_posix() != "lib.rs"
        and p.relative_to(repo_root).as_posix() in file_to_comp
    }

    core_sym_to_mod = _check_declared_rust_mods(core_dir / "lib.rs", set(rust_mod_to_comp), repo_root, violations)
    _check_declared_rust_mods(ffi_dir / "lib.rs", ffi_mods, repo_root, violations)

    rust_root_to_comp = {
        **{sym: rust_mod_to_comp[mod] for sym, mod in core_sym_to_mod.items() if mod in rust_mod_to_comp},
        **rust_mod_to_comp,
    }

    for crate_dir, files, is_ffi in ((ffi_dir, ffi_files, True), (core_dir, core_files, False)):
        comp_mod_refs: dict[str, list[tuple[tuple[str, ...], set[tuple[str, ...]]]]] = defaultdict(list)
        for p in files:
            rel = p.relative_to(repo_root).as_posix()
            if (owner := file_to_comp.get(rel)) is None:
                continue
            code = _strip_rust_cfg_test(_strip_rust_comments_and_strings(p.read_text(encoding="utf-8")))
            mod_path = _rust_module_path(p.relative_to(crate_dir))
            crate_refs = _extract_rust_crate_paths(code, mod_path)
            comp_mod_refs[owner].append((mod_path, crate_refs))
            edge_refs = _extract_rust_external_paths(code, "piper_loader_core") if is_ffi else crate_refs
            for dst in sorted({dst for ref in edge_refs if (dst := rust_root_to_comp.get(ref[0])) is not None}):
                _record_comp_edge(manifest, comp_edges, owner, dst, rel, violations)
        for cname, mod_refs in sorted(comp_mod_refs.items()):
            _check_rust_sibling_cycles(cname, mod_refs, violations)


def _check_graph_ceilings(
    manifest: Manifest,
    comp_edges: dict[str, set[str]],
    reduced: dict[str, set[str]],
    violations: list[str],
) -> tuple[str, ...]:
    diagram_edges = sum(len(v) for v in reduced.values())
    all_longest = _longest_paths(comp_edges)
    longest_chain = max(all_longest.values(), key=len) if all_longest else ()
    if len(manifest.components) > manifest.max_components:
        violations.append(
            f"max_components exceeded ({len(manifest.components)} > {manifest.max_components}) "
            "(consolidate modules or justify raising [metrics].max_components)"
        )
    if diagram_edges > manifest.max_diagram_edges:
        violations.append(
            f"max_diagram_edges exceeded ({diagram_edges} > {manifest.max_diagram_edges}) "
            "(simplify wiring or justify raising [metrics].max_diagram_edges)"
        )
    if (chain_depth := max(0, len(longest_chain) - 1)) > manifest.max_import_chain_depth:
        violations.append(
            f"max_import_chain_depth exceeded ({chain_depth} > {manifest.max_import_chain_depth}): "
            f"{' -> '.join(longest_chain)} (flatten layering or justify raising [metrics].max_import_chain_depth)"
        )
    return longest_chain


def _check_structural_policies(
    manifest: Manifest,
    comp_edges: dict[str, set[str]],
    reduced: dict[str, set[str]],
    all_classes: list[ClassInfo],
    all_passthroughs: dict[str, str],
    violations: list[str],
) -> tuple[str, ...]:
    for cname, comp in sorted(manifest.components.items()):
        for stale in sorted((comp.deps & set(manifest.components)) - comp_edges[cname]):
            violations.append(
                f"manifest: stale dependency '{stale}' on component '{cname}' "
                f"(remove from [components.{cname}].deps in architecture.toml)"
            )
    for cycle in _find_cycles(comp_edges):
        violations.append(f"cyclic component dependency: {cycle} (break cycle into a 1-way DAG)")

    seams = {cls.seam_id for cls in all_classes if cls.is_seam}
    violations.extend(
        f"unregistered Protocol/ABC seam: {seam} "
        "(prefer concrete types, or register in [seams].registered in architecture.toml)"
        for seam in sorted(seams - manifest.registered_seams)
    )
    violations.extend(
        f"manifest: stale [seams] entry: {seam} (remove from [seams].registered in architecture.toml)"
        for seam in sorted(manifest.registered_seams - seams)
    )

    max_inh = manifest.max_behavioral_inheritance_depth
    violations.extend(
        f"max_behavioral_inheritance_depth exceeded ({depth} > {max_inh}): {cid} "
        "(favor composition over inheritance)"
        for cid, depth in sorted(_compute_behavioral_inheritance(all_classes).items())
        if depth > max_inh
    )

    active_passthroughs = {
        sid: tgt
        for sid, tgt in all_passthroughs.items()
        if not _is_exempt_passthrough(tgt, manifest.passthrough_exempt_targets)
    }
    violations.extend(
        f"pure pass-through callable: {sid} -> {tgt}(...) (call target directly instead of wrapping)"
        for sid, tgt in sorted(active_passthroughs.items())
        if sid not in manifest.debt_passthrough_callables
    )
    violations.extend(
        f"manifest: stale [debt].passthrough_callables '{sid}' (remove from architecture.toml)"
        for sid in sorted(manifest.debt_passthrough_callables - set(active_passthroughs))
    )
    return _check_graph_ceilings(manifest, comp_edges, reduced, violations)


def analyze_architecture(
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | None = None,
) -> ArchitectureAnalysis:
    """Validate ``architecture.toml`` against all Python and Rust production source files."""
    manifest = load_manifest(manifest_path or (repo_root / "architecture.toml"))
    violations: list[str] = []
    declared_edges = _validate_manifest_structure(manifest, repo_root, violations)

    py_files, ffi_files, core_files = _discover_source_files(manifest, repo_root)
    file_to_comp, file_locs = _map_files_and_check_locs(
        manifest, repo_root, [*py_files, *ffi_files, *core_files], violations
    )

    py_dir = repo_root / manifest.python_root
    pkg_name = py_dir.name
    py_key_to_comp = {
        p.relative_to(py_dir).with_suffix("").as_posix(): owner
        for p in py_files
        if (owner := file_to_comp.get(p.relative_to(repo_root).as_posix())) is not None
    }
    known_py_keys = set(py_key_to_comp)

    comp_edges: dict[str, set[str]] = {c: set() for c in manifest.components}
    py_file_edges: dict[str, set[str]] = {}
    all_classes: list[ClassInfo] = []
    all_passthroughs: dict[str, str] = {}

    for p in py_files:
        rel = p.relative_to(repo_root).as_posix()
        owner = file_to_comp.get(rel)
        if owner is None or p.suffix != ".py":
            continue
        mod_key = p.relative_to(py_dir).with_suffix("").as_posix()
        target_keys, classes, passthroughs = _check_python_module(
            rel, mod_key, pkg_name, p.read_text(encoding="utf-8"), manifest, known_py_keys, violations
        )
        py_file_edges[mod_key] = target_keys
        for dst_key in sorted(target_keys):
            _record_comp_edge(manifest, comp_edges, owner, py_key_to_comp[dst_key], rel, violations)
        all_classes.extend(classes)
        all_passthroughs.update(passthroughs)

    for cycle in _find_cycles(py_file_edges):
        violations.append(f"cyclic Python module dependency: {cycle} (break cycle into a 1-way import DAG)")

    _analyze_rust_files(manifest, repo_root, ffi_files, core_files, file_to_comp, comp_edges, violations)
    reduced = _transitive_reduction(declared_edges)
    longest_chain = _check_structural_policies(
        manifest, comp_edges, reduced, all_classes, all_passthroughs, violations
    )

    return ArchitectureAnalysis(
        manifest=manifest,
        file_to_comp=file_to_comp,
        file_locs=file_locs,
        comp_edges=comp_edges,
        reduced_edges=reduced,
        longest_chain=longest_chain,
        violations=tuple(sorted(violations)),
    )


# --- ARCHITECTURE.md generator & X-Ray report ---------------------------------


def render_architecture_doc(analysis: ArchitectureAnalysis) -> str:
    """Render deterministic ``ARCHITECTURE.md`` from ``architecture.toml``."""
    m = analysis.manifest
    reduced = analysis.reduced_edges
    lines = [
        "<!-- AUTO-GENERATED from architecture.toml by tools/check_architecture.py. -->",
        "<!-- Do not edit by hand; run: uv run --no-sync python tools/check_architecture.py --write-doc -->",
        "",
        "# Architecture",
        "",
        "Piper Loader enforces a closed-world, strictly acyclic Rust + Python module DAG defined in "
        "[`architecture.toml`](architecture.toml) and verified in CI by "
        "[`tools/check_architecture.py`](tools/check_architecture.py).",
        "",
        "## Unified Layered Dependency DAG",
        "",
        "Dependencies flow strictly top-to-bottom from the Python API through the PyO3 FFI boundary "
        "to Rust primitives (transitive shortcuts omitted in the diagram; exact direct dependencies "
        "are listed in the table below).",
        "",
        "```mermaid",
        "flowchart TD",
    ]
    for layer in m.layers:
        nodes = sorted(k for k, c in m.components.items() if c.layer == layer)
        if nodes:
            lines.append(f'    subgraph layer_{layer}["{layer}"]')
            lines.extend(f'        {n}["{n}"]' for n in nodes)
            lines.append("    end")
    lines.extend(f"    {s} --> {d}" for s in sorted(reduced) for d in sorted(reduced[s]))
    lines.extend(
        [
            "```",
            "",
            "## Subsystems",
            "",
            "| Layer | Tier | Component | Path | Owns | Allowed deps |",
            "|---|---|---|---|---|---|",
        ]
    )
    for layer in m.layers:
        for k, c in sorted((k, c) for k, c in m.components.items() if c.layer == layer):
            paths = ", ".join(f"`{p}`" for p in c.paths)
            deps = ", ".join(f"`{d}`" for d in sorted(c.deps)) or "—"
            lines.append(f"| `{layer}` | {c.tier} | `{k}` | {paths} | {c.owns} | {deps} |")

    seams_str = ", ".join(f"`{s}`" for s in sorted(m.registered_seams)) or "none"
    pt_debt = ", ".join(f"`{s}`" for s in sorted(m.debt_passthrough_callables)) or "none"
    loc_debt = ", ".join(f"`{k}` ({v})" for k, v in sorted(m.debt_file_loc.items())) or "none"
    lines.extend(
        [
            "",
            "## Enforced Structural Ceilings",
            "",
            "Ratcheted bounds in `architecture.toml` `[metrics]` "
            "(run `uv run --no-sync python tools/check_architecture.py --report` for the X-Ray):",
            "",
            "| Guardrail | CI Ceiling |",
            "|---|---:|",
            "| Component / Python-module / Rust-submodule import cycles | 0 |",
            f"| Components (`max_components`) | {m.max_components} |",
            f"| Reduced diagram arrows (`max_diagram_edges`) | {m.max_diagram_edges} |",
            f"| Max unified import chain depth | {m.max_import_chain_depth} |",
            f"| Max Python behavioral inheritance depth | {m.max_behavioral_inheritance_depth} |",
            f"| Max production file LOC (new files) | {m.max_file_loc} |",
            "",
            "## Seams & Structural Debt Tracker",
            "",
            f"- **Registered `Protocol`/`ABC` seams ({len(m.registered_seams)}):** {seams_str}",
            f"- **Grandfathered files > {m.max_file_loc} LOC ({len(m.debt_file_loc)}):** {loc_debt}",
            f"- **Pass-through callables ({len(m.debt_passthrough_callables)}):** {pt_debt}",
            "",
        ]
    )
    return "\n".join(lines)


def format_report(analysis: ArchitectureAnalysis) -> str:
    """Render an actionable Restructuring X-Ray for Rust + Python."""
    m = analysis.manifest
    diagram_edges = sum(len(v) for v in analysis.reduced_edges.values())
    chain_depth = max(0, len(analysis.longest_chain) - 1)
    fan_in: dict[str, int] = defaultdict(int)
    for dsts in analysis.comp_edges.values():
        for dst in dsts:
            fan_in[dst] += 1

    lines = [
        "=== Unified Rust + Python Architecture Scorecard ===",
        f"Components: {len(m.components)} / {m.max_components}  "
        f"Diagram edges: {diagram_edges} / {m.max_diagram_edges}  "
        f"Longest chain: {chain_depth} / {m.max_import_chain_depth}",
        f"Tracked files: {len(analysis.file_locs)}  "
        f"Files > {m.max_file_loc} LOC: {len(m.debt_file_loc)}  "
        f"Seams: {len(m.registered_seams)}  "
        f"Pass-through debt: {len(m.debt_passthrough_callables)}",
        "",
        f"Longest chain: {' -> '.join(analysis.longest_chain)}",
        "",
        "Top fan-in components:",
    ]
    for comp, count in sorted(fan_in.items(), key=lambda kv: (-kv[1], kv[0]))[:8]:
        lines.append(f"  {count:2d} callers <- {comp}")
    lines.append("\nLargest production files (context-isolation hotspots):")
    for rel, loc in sorted(analysis.file_locs.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        cap = m.debt_file_loc.get(rel, m.max_file_loc)
        lines.append(f"  {loc:5d} / {cap:4d} LOC  {rel}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for validating ``architecture.toml`` and syncing ``ARCHITECTURE.md``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    doc_group = parser.add_mutually_exclusive_group()
    doc_group.add_argument("--write-doc", action="store_true")
    doc_group.add_argument("--check-doc", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.manifest.resolve().parent
    analysis = analyze_architecture(repo_root=repo_root, manifest_path=args.manifest)
    if args.report:
        sys.stdout.write(format_report(analysis) + "\n")
    if analysis.violations:
        sys.stderr.write("Architecture guardrail violations found:\n")
        for violation in analysis.violations:
            sys.stderr.write(f"  - {violation}\n")
        return 1

    rendered = render_architecture_doc(analysis)
    doc_path = (repo_root / analysis.manifest.doc_path).resolve()
    if not analysis.manifest.doc_path or doc_path == repo_root or not doc_path.is_relative_to(repo_root):
        sys.stderr.write(f"invalid doc_path (must stay inside repository root): {analysis.manifest.doc_path!r}\n")
        return 1
    if args.write_doc:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(rendered, encoding="utf-8", newline="\n")
        sys.stdout.write(f"Wrote {doc_path.relative_to(repo_root).as_posix()}\n")
    elif args.check_doc:
        current = doc_path.read_text(encoding="utf-8") if doc_path.is_file() else None
        if current != rendered:
            sys.stderr.write(
                f"{analysis.manifest.doc_path} is out of date; run: "
                "uv run --no-sync python tools/check_architecture.py --write-doc\n"
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
