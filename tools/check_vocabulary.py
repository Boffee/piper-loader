"""Verify Piper Loader's shared Rust + Python vocabulary against ``architecture.toml``.

Lightweight bi-directional sign-off tripwire driven by ``vocabulary/*.toml``:
- Validates TOML structure, single-line definitions, alphabetical cluster ordering, and uniqueness
- Maps every production Python (`.py`/`.pyi`) and Rust (`.rs`) file to its ``architecture.toml`` component
- Forward check 1: flags any leading word on functions/methods crossing 2+ components
  not defined in ``vocabulary/verbs.toml``
- Forward check 2: flags any declared identifier word crossing 3+ components
  not defined in ``vocabulary/verbs.toml`` or ``vocabulary/terms.toml``
- Reverse check: flags any dictionary entry no longer used anywhere in production code
- Report mode (``--report``): dumps the full empirical cross-component inventory
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "architecture.toml"
DEFAULT_VOCABULARY_DIR = REPO_ROOT / "vocabulary"

VERBS_FILENAME = "verbs.toml"
TERMS_FILENAME = "terms.toml"
DICTIONARY_FILES: tuple[str, ...] = (VERBS_FILENAME, TERMS_FILENAME)

MIN_LEADING_VERB_COMPONENTS = 2
MIN_SHARED_WORD_COMPONENTS = 3

_KEY_RE = re.compile(r"^[a-z]{2,}$")
_CAMEL_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")

# Mixed-case systems/ML compounds whose internal casing would otherwise split into fragments.
_MIXED_CASE_TOKENS: tuple[tuple[str, str], ...] = (
    ("NVMe", "_nvme_"), ("ROCm", "_rocm_"), ("MoE", "_moe_"),
    ("LoRA", "_lora_"), ("PyTorch", "_pytorch_"), ("DirectIO", "_direct_io_"),
)
_EXPLICIT_PLURALS: dict[str, str] = {"axes": "axis", "ids": "id", "indices": "index"}
_PY_PROPERTY_DECORATORS: frozenset[str] = frozenset({"property", "cached_property", "setter", "deleter"})

# Standard Rust traits whose method names are pinned by the Rust standard library.
_RUST_STD_TRAITS: frozenset[str] = frozenset({
    "AsMut", "AsRef", "Clone", "Copy", "Debug", "Default", "Deref", "DerefMut",
    "Display", "Drop", "Eq", "Error", "From", "Hash", "Into", "IntoIterator",
    "Iterator", "Ord", "PartialEq", "PartialOrd", "Send", "Sync", "TryFrom", "TryInto",
})
_RUST_EXEMPT_LEADING_FNS: frozenset[str] = frozenset({"new"})
_RUST_PYO3_SKIP_LEADING_ATTRS: frozenset[str] = frozenset({"getter", "setter", "new"})
_RUST_BRACKETS: dict[str, str] = {"(": ")", "[": "]", "{": "}", "#[": "]", "#![": "]"}
_RUST_CLOSERS: frozenset[str] = frozenset({")", "]", "}"})
_RUST_SEMI_KEYWORDS: frozenset[str] = frozenset({"use", "static", "type", "let"})
_RUST_ITEM_KEYWORDS = frozenset({"mod", "fn", "struct", "enum", "trait", "impl", "extern", "union", "macro_rules"})
_RUST_CONST_FN_NEXT: frozenset[str] = frozenset({"fn", "unsafe", "extern"})
_RUST_DECL_KEYWORDS: frozenset[str] = frozenset({"struct", "enum", "trait", "type", "const", "static"})

_RUST_COMMENT_OR_LIT_RE = re.compile(
    r"/\*"
    r"|//[^\n]*"
    r'|(?<![A-Za-z0-9_])[bc]?r(#*)"[\s\S]*?"\1'
    r'|(?<![A-Za-z0-9_])[bc]?"(?:\\[\s\S]|[^"\\])*"'
    r"|(?<![A-Za-z0-9_])b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'"
)
_RUST_TOKEN_RE = re.compile(r"#!\[|#\[|->|=>|::|'[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*|[{}()\[\]<>;,:!=&*]")


@dataclass(frozen=True)
class VocabularyIssue:
    """Single actionable violation found by the vocabulary check."""

    category: str
    message: str


@dataclass
class _TokenBucket:
    components: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    examples: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def add(self, token: str, component: str, example: str) -> None:
        if len(token) < 2 or token.isdigit():
            return
        self.components[token].add(component)
        if example not in self.examples[token] and len(self.examples[token]) < 4:
            self.examples[token].append(example)


@dataclass(frozen=True)
class _FileRecorder:
    rel_posix: str
    component: str
    words: _TokenBucket
    leading: _TokenBucket

    def word(self, ident: str) -> None:
        for token in split_identifier(ident):
            self.words.add(token, self.component, ident)

    def lead(self, fn_name: str) -> None:
        if tokens := split_identifier(fn_name):
            self.leading.add(tokens[0], self.component, f"{self.rel_posix}:{fn_name}")


def split_identifier(name: str) -> list[str]:
    """Split a snake_case or CamelCase identifier into normalized lowercase tokens."""
    normalized = name
    for compound, replacement in _MIXED_CASE_TOKENS:
        if compound in normalized:
            normalized = normalized.replace(compound, replacement)
    return [match.lower() for part in normalized.split("_") if part for match in _CAMEL_TOKEN_RE.findall(part)]


def _has_vowel(word: str) -> bool:
    return any(ch in "aeiouy" for ch in word)


def _inflection_bases(word: str) -> tuple[str, ...]:
    """Return candidate base lemmas for regular English inflections of ``word``."""
    candidates: list[str] = []
    if (explicit := _EXPLICIT_PLURALS.get(word)) is not None:
        candidates.append(explicit)
    if len(word) > 4 and word.endswith("ies"):
        candidates.append(word[:-3] + "y")
    if len(word) > 4 and word.endswith("es") and _has_vowel(word[:-2]):
        candidates.append(word[:-2])
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss") and _has_vowel(word[:-1]):
        candidates.append(word[:-1])
    if len(word) > 4 and word.endswith("ied"):
        candidates.append(word[:-3] + "y")
    if len(word) >= 4 and word.endswith("ed"):
        if len(word) > 4 and _has_vowel(word[:-2]):
            candidates.append(word[:-2])
        if _has_vowel(word[:-1]):
            candidates.append(word[:-1])
        if len(word) > 5 and word[-3] == word[-4] and _has_vowel(word[:-3]):
            candidates.append(word[:-3])
    if len(word) > 5 and word.endswith("ing") and _has_vowel(word[:-3]):
        candidates.append(word[:-3])
        candidates.append(word[:-3] + "e")
        if len(word) > 6 and word[-4] == word[-5]:
            candidates.append(word[:-4])
    return tuple(dict.fromkeys(candidates))


def _resolve_entry(word: str, entries: frozenset[str]) -> str | None:
    """Resolve ``word`` to an exact entry first, else a regular-inflection base entry."""
    return word if word in entries else next((b for b in _inflection_bases(word) if b in entries), None)


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


# --- Manifest & file discovery ------------------------------------------------


def _require_str(mapping: dict[str, object], key: str, section: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip("/"):
        raise ValueError(f"{section}: '{key}' must be a non-empty string")
    return value.strip("/")


def _load_manifest_files(manifest_path: Path, repo_root: Path) -> tuple[list[tuple[Path, str, str]], list[str]]:
    """Validate ``architecture.toml`` roots/components and map every production file."""
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    py_root = _require_str(raw, "python_root", "architecture.toml")
    core_root = _require_str(raw, "rust_core_root", "architecture.toml")
    ffi_root = _require_str(raw, "rust_ffi_root", "architecture.toml")

    components_raw = raw.get("components", {})
    if not isinstance(components_raw, dict):
        raise ValueError("architecture.toml: [components] must be a table")
    comp_paths: dict[str, tuple[str, ...]] = {}
    for name, body in components_raw.items():
        sec = f"architecture.toml [components.{name}]"
        if not isinstance(body, dict) or ("path" in body) == ("paths" in body):
            raise ValueError(f"{sec}: must be a table setting exactly one of 'path' or 'paths'")
        if "path" in body:
            comp_paths[name] = (_require_str(body, "path", sec),)
        else:
            vals = body["paths"]
            if not isinstance(vals, list) or not vals or not all(isinstance(p, str) and p.strip("/") for p in vals):
                raise ValueError(f"{sec}: 'paths' must be a non-empty list of strings")
            comp_paths[name] = tuple(p.strip("/") for p in vals)

    def rust_files(crate_dir: Path, *, include_lib: bool) -> list[Path]:
        if not crate_dir.is_dir():
            return []
        return [
            p
            for p in sorted(crate_dir.rglob("*.rs"))
            if (include_lib or p.relative_to(crate_dir).as_posix() != "lib.rs")
            and p.name != "tests.rs"
            and "tests" not in p.relative_to(crate_dir).parts[:-1]
        ]

    py_dir = repo_root / py_root
    all_files = [
        *(sorted((*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi"))) if py_dir.is_dir() else []),
        *rust_files(repo_root / ffi_root, include_lib=True),
        *rust_files(repo_root / core_root, include_lib=False),
    ]

    mapped: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    for path in all_files:
        rel = path.relative_to(repo_root).as_posix()
        matched = [c for c, specs in comp_paths.items() if any(rel == s or rel.startswith(f"{s}/") for s in specs)]
        if not matched:
            errors.append(f"unregistered source file in architecture.toml: {rel}")
        elif len(matched) > 1:
            errors.append(f"ambiguous ownership in architecture.toml for {rel}: matched {', '.join(sorted(matched))}")
        else:
            mapped.append((path, rel, matched[0]))
    return mapped, errors


# --- Rust token-stream declaration extractor ----------------------------------


def _strip_rust_comments_and_strings(src: str) -> str:
    """Replace Rust comments (including nested ``/* */``) and string/char literals with spaces."""
    out: list[str] = []
    pos, n = 0, len(src)
    while (match := _RUST_COMMENT_OR_LIT_RE.search(src, pos)) is not None:
        out.extend((src[pos : match.start()], " "))
        if match.group(0) == "/*":
            depth, i = 1, match.end()
            while i < n and depth > 0:
                if src[i : i + 2] == "/*":
                    depth, i = depth + 1, i + 2
                elif src[i : i + 2] == "*/":
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            pos = i
        else:
            pos = match.end()
    out.append(src[pos:])
    return "".join(out)


def _skip_group(tokens: list[str], i: int) -> int:
    """Return index just past the matching closing delimiter for ``tokens[i]``."""
    open_tok = tokens[i]
    close = ">" if open_tok == "<" else _RUST_BRACKETS[open_tok]
    nested_angles = open_tok == "<"
    i += 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == close:
            return i + 1
        i = _skip_group(tokens, i) if (tok in _RUST_BRACKETS or (nested_angles and tok == "<")) else i + 1
    return len(tokens)


def _find_token(tokens: list[str], i: int, stops: frozenset[str], *, angles: bool = True) -> int:
    """Advance past balanced groups until a token in ``stops`` (or end of ``tokens``)."""
    while i < len(tokens):
        tok = tokens[i]
        if tok in stops:
            return i
        i = _skip_group(tokens, i) if (tok in _RUST_BRACKETS or (angles and tok == "<")) else i + 1
    return len(tokens)


def _skip_rust_attrs(tokens: list[str], i: int, pending_attrs: set[str] | None = None) -> tuple[int, bool]:
    """Skip consecutive ``#[...]`` attributes, collecting leaf names and flagging ``#[cfg(test)]``."""
    is_cfg_test = False
    while i < len(tokens) and tokens[i] == "#[":
        end = _skip_group(tokens, i)
        inner = tokens[i + 1 : end - 1]
        if inner == ["cfg", "(", "test", ")"]:
            is_cfg_test = True
        elif pending_attrs is not None:
            head_end = _find_token(inner, 0, frozenset({"(", "="}), angles=False)
            if head_end > 0 and inner[head_end - 1].isidentifier():
                pending_attrs.add(inner[head_end - 1])
        i = end
    return i, is_cfg_test


def _extract_rust_named_fields(tokens: list[str]) -> list[str]:
    """Extract parameter or struct-field identifiers immediately preceding top-level ``:``."""
    names: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        end = _find_token(tokens, i, frozenset({","}), angles=True)
        j, is_cfg_test = _skip_rust_attrs(tokens, i)
        if not is_cfg_test and j < end:
            colon = _find_token(tokens, j, frozenset({":", ","}), angles=True)
            if j < colon < end and tokens[colon - 1].isidentifier() and tokens[colon - 1] not in {"self", "_"}:
                names.append(tokens[colon - 1])
        i = end + 1
    return names


def _extract_rust_enum_members(tokens: list[str]) -> list[str]:
    """Extract enum variant names and struct-variant field names, safely skipping discriminants."""
    names: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        i, is_cfg_test = _skip_rust_attrs(tokens, i)
        if i >= n:
            break
        if tokens[i].isidentifier():
            if not is_cfg_test:
                names.append(tokens[i])
            i += 1
            if i < n and tokens[i] == "{":
                end = _skip_group(tokens, i)
                if not is_cfg_test:
                    names.extend(_extract_rust_named_fields(tokens[i + 1 : end - 1]))
                i = end
        while i < n and tokens[i] != ",":
            if tokens[i] in _RUST_BRACKETS:
                i = _skip_group(tokens, i)
            elif tokens[i] == "::" and i + 1 < n and tokens[i + 1] == "<":
                i = _skip_group(tokens, i + 1)
            else:
                i += 1
        i += 1
    return names


def _skip_rust_qualifiers(tokens: list[str], i: int) -> int:
    """Skip leading visibility/item qualifiers (``pub(...)``, ``async``, ``unsafe``, ``extern``, ``const fn``)."""
    n = len(tokens)
    while i < n:
        tok, nxt = tokens[i], (tokens[i + 1] if i + 1 < n else "")
        if tok == "pub":
            i = _skip_group(tokens, i + 1) if nxt == "(" else i + 1
        elif (
            tok in {"default", "async", "unsafe"}
            or (tok == "extern" and nxt != "{")
            or (tok == "const" and nxt in _RUST_CONST_FN_NEXT)
        ):
            i += 1
        else:
            break
    return i


def _is_rust_std_trait_impl(tokens: list[str], impl_pos: int, brace_pos: int) -> bool:
    j = impl_pos + 1
    if j < brace_pos and tokens[j] == "<":
        j = _skip_group(tokens, j)
    if j < brace_pos and tokens[j] == "!":
        j += 1
    for_pos = _find_token(tokens, j, frozenset({"for", "where", "{"}), angles=True)
    if for_pos >= brace_pos or tokens[for_pos] != "for":
        return False
    path_end = _find_token(tokens, j, frozenset({"<", "for"}), angles=False)
    idents = [t for t in tokens[j:path_end] if t.isidentifier()]
    return bool(idents) and idents[-1] in _RUST_STD_TRAITS


def _is_rust_infallible_getter(tokens: list[str], rp: int, param_toks: list[str]) -> bool:
    """Return True for ``fn name(&self) -> T`` zero-arg non-unit, non-Result accessors."""
    if param_toks not in (["&", "self"], ["&", "self", ","]) or rp >= len(tokens) or tokens[rp] != "->":
        return False
    ret = tokens[rp + 1 : _find_token(tokens, rp + 1, frozenset({"{", ";", "where"}), angles=True)]
    return bool(ret) and ret != ["(", ")"] and not any(t.isidentifier() and t.endswith("Result") for t in ret)


def _skip_cfg_test_item(tokens: list[str], i: int) -> int:
    n = len(tokens)
    q = _skip_rust_qualifiers(tokens, i)
    if q >= n:
        return n
    kw = tokens[q]
    if kw in _RUST_SEMI_KEYWORDS or (kw == "const" and (q + 1 >= n or tokens[q + 1] not in _RUST_CONST_FN_NEXT)):
        stops, angles = frozenset({";"}), False
    elif kw in _RUST_ITEM_KEYWORDS:
        stops, angles = frozenset({"{", ";"}), True
    else:
        stops, angles = frozenset({"{", ";", ","}), False
    stop = _find_token(tokens, q, stops | _RUST_CLOSERS, angles=angles)
    if stop >= n or tokens[stop] in _RUST_CLOSERS:
        return stop
    if tokens[stop] == "{":
        end = _skip_group(tokens, stop)
        return _skip_cfg_test_item(tokens, end + 1) if end < n and tokens[end] == "else" else end
    return stop + 1


def _consume_rust_fn(
    tokens: list[str], j: int, attrs: set[str], in_std: bool, rec: _FileRecorder
) -> tuple[int, bool] | None:
    n = len(tokens)
    if j + 1 >= n or not tokens[j + 1].isidentifier():
        return None
    fn_name = tokens[j + 1]
    k = _skip_group(tokens, j + 2) if j + 2 < n and tokens[j + 2] == "<" else j + 2
    if k >= n or tokens[k] != "(":
        return None
    rp = _skip_group(tokens, k)
    param_toks = tokens[k + 1 : rp - 1]
    if not _is_dunder(fn_name):
        rec.word(fn_name)
        if not (
            in_std
            or fn_name in _RUST_EXEMPT_LEADING_FNS
            or bool(attrs & _RUST_PYO3_SKIP_LEADING_ATTRS)
            or _is_rust_infallible_getter(tokens, rp, param_toks)
        ):
            rec.lead(fn_name)
    for pname in _extract_rust_named_fields(param_toks):
        rec.word(pname)
    return rp, False


def _consume_rust_type_decl(tokens: list[str], j: int, rec: _FileRecorder) -> tuple[int, bool] | None:
    n, kw = len(tokens), tokens[j]
    k = j + 2 if (kw == "static" and j + 1 < n and tokens[j + 1] == "mut") else j + 1
    if k >= n or not tokens[k].isidentifier():
        return None
    rec.word(tokens[k])
    k = _skip_group(tokens, k + 1) if k + 1 < n and tokens[k + 1] == "<" else k + 1
    if kw == "struct" and k < n and tokens[k] == "(":
        return _skip_group(tokens, k), False
    if kw in {"struct", "enum"}:
        stop = _find_token(tokens, k, frozenset({"{", ";"}), angles=True)
        if stop < n and tokens[stop] == "{":
            end = _skip_group(tokens, stop)
            extract = _extract_rust_named_fields if kw == "struct" else _extract_rust_enum_members
            for member in extract(tokens[stop + 1 : end - 1]):
                rec.word(member)
            return end, True
        return stop, False
    return k, False


def _scan_rust_decl(
    tokens: list[str], j: int, attrs: set[str], in_std: bool, rec: _FileRecorder
) -> tuple[int, bool] | None:
    n, kw = len(tokens), tokens[j]
    if kw == "extern" and j + 1 < n and tokens[j + 1] == "{":
        return _skip_group(tokens, j + 1), True
    if kw == "macro_rules" and j + 2 < n and tokens[j + 1] == "!" and tokens[j + 2].isidentifier():
        rec.word(tokens[j + 2])
        body = j + 3
        return (_skip_group(tokens, body) if body < n and tokens[body] in _RUST_BRACKETS else body), True
    if kw == "fn":
        return _consume_rust_fn(tokens, j, attrs, in_std, rec)
    if kw in _RUST_DECL_KEYWORDS:
        return _consume_rust_type_decl(tokens, j, rec)
    return None


def _scan_rust_source(source: str, rec: _FileRecorder) -> None:
    """Tokenize and extract declared Rust identifiers and leading fn names from one ``.rs`` file."""
    tokens = _RUST_TOKEN_RE.findall(_strip_rust_comments_and_strings(source))
    n, i, brace_depth = len(tokens), 0, 0
    impl_stack: list[tuple[int, bool]] = []
    pending_attrs: set[str] = set()
    at_item_start = True

    while i < n:
        tok = tokens[i]
        if tok == "#![":
            i = _skip_group(tokens, i)
            continue
        if tok == "#[":
            i, is_cfg_test = _skip_rust_attrs(tokens, i, pending_attrs)
            if is_cfg_test:
                i = _skip_cfg_test_item(tokens, i)
                pending_attrs.clear()
                at_item_start = True
            continue
        if tok in {"{", "}", ";"}:
            if tok == "{":
                brace_depth += 1
            elif tok == "}":
                brace_depth = max(0, brace_depth - 1)
                while impl_stack and impl_stack[-1][0] >= brace_depth:
                    impl_stack.pop()
            pending_attrs.clear()
            at_item_start, i = True, i + 1
            continue

        if at_item_start and (j := _skip_rust_qualifiers(tokens, i)) < n:
            if (
                tokens[j] == "impl"
                and (brace := _find_token(tokens, j + 1, frozenset({"{", ";"}), angles=True)) < n
                and tokens[brace] == "{"
            ):
                impl_stack.append((brace_depth, _is_rust_std_trait_impl(tokens, j, brace)))
                brace_depth += 1
                pending_attrs.clear()
                at_item_start, i = True, brace + 1
                continue
            in_std = bool(impl_stack) and impl_stack[-1][1] and brace_depth == impl_stack[-1][0] + 1
            if (res := _scan_rust_decl(tokens, j, set(pending_attrs), in_std, rec)) is not None:
                pending_attrs.clear()
                i, at_item_start = res
                continue

        at_item_start, i = False, i + 1


# --- Python AST extraction ----------------------------------------------------


def _is_py_property_like(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.id if isinstance(target, ast.Name) else (target.attr if isinstance(target, ast.Attribute) else "")
        if name in _PY_PROPERTY_DECORATORS:
            return True
    return False


def _self_attr(target: ast.expr) -> str | None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
        and not _is_dunder(target.attr)
    ):
        return target.attr
    return None


def _extract_py_idents(node: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not _is_dunder(node.name):
            names.append(node.name)
        args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        names.extend(a.arg for a in args if a.arg not in {"self", "cls"})
        names.extend(e.arg for e in (node.args.vararg, node.args.kwarg) if e is not None)
    elif isinstance(node, ast.ClassDef):
        names.append(node.name)
    elif isinstance(node, ast.TypeAlias):
        names.append(node.name.id)
    elif isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name) and not _is_dunder(node.target.id):
            names.append(node.target.id)
        elif (attr := _self_attr(node.target)) is not None:
            names.append(attr)
    elif isinstance(node, ast.Assign):
        names.extend(attr for t in node.targets if (attr := _self_attr(t)) is not None)
    return names


def _scan_python_source(source: str, rec: _FileRecorder) -> None:
    tree = ast.parse(source, filename=rec.rel_posix)
    for node in tree.body:
        fns = (
            [node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if isinstance(node, ast.ClassDef)
            else []
        )
        for fn in fns:
            if not (_is_dunder(fn.name) or _is_py_property_like(fn)):
                rec.lead(fn.name)

    for body in (tree.body, *(n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef))):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and not _is_dunder(target.id):
                        rec.word(target.id)

    for node in ast.walk(tree):
        for ident in _extract_py_idents(node):
            rec.word(ident)


# --- Dictionary loading, checking, and reporting ------------------------------


def _scan_repo(manifest_path: Path, repo_root: Path) -> tuple[_TokenBucket, _TokenBucket, list[str]]:
    mapped, manifest_errors = _load_manifest_files(manifest_path, repo_root)
    words, leading = _TokenBucket(), _TokenBucket()
    for path, rel_posix, component in mapped:
        rec = _FileRecorder(rel_posix, component, words, leading)
        source = path.read_text(encoding="utf-8")
        if path.suffix in {".py", ".pyi"}:
            _scan_python_source(source, rec)
        elif path.suffix == ".rs":
            _scan_rust_source(source, rec)
    return words, leading, manifest_errors


def _load_cluster(
    filename: str,
    cluster: str,
    body: object,
    entries: dict[str, tuple[str, str]],
    verbs: set[str],
    issues: list[VocabularyIssue],
) -> None:
    if not isinstance(body, dict) or not body:
        issues.append(VocabularyIssue("schema", f"{filename} [{cluster}]: cluster must be a non-empty table"))
        return
    if list(body.keys()) != sorted(body.keys()):
        issues.append(VocabularyIssue("hygiene", f"{filename} [{cluster}]: entries must be sorted alphabetically"))
    for term, definition in body.items():
        if _KEY_RE.match(term) is None:
            issues.append(
                VocabularyIssue("schema", f"{filename} [{cluster}]: invalid term {term!r} (>=2 lowercase letters)")
            )
        elif not isinstance(definition, str) or not definition.strip() or "\n" in definition:
            issues.append(
                VocabularyIssue("schema", f"{filename} [{cluster}].{term}: definition must be a single-line string")
            )
        elif term in entries:
            pf, pc = entries[term]
            issues.append(
                VocabularyIssue("duplicate", f"duplicate term {term!r} in {filename} [{cluster}] (also in {pf} [{pc}])")
            )
        else:
            entries[term] = (filename, cluster)
            if filename == VERBS_FILENAME:
                verbs.add(term)


def _load_dictionaries(
    vocabulary_dir: Path,
) -> tuple[dict[str, tuple[str, str]], frozenset[str], list[VocabularyIssue], bool]:
    issues: list[VocabularyIssue] = []
    entries: dict[str, tuple[str, str]] = {}
    verbs: set[str] = set()
    unreadable = False

    if vocabulary_dir.is_dir():
        for extra in sorted(p.name for p in vocabulary_dir.glob("*.toml") if p.name not in DICTIONARY_FILES):
            msg = f"unexpected dictionary file {extra!r} (expected {', '.join(DICTIONARY_FILES)})"
            issues.append(VocabularyIssue("schema", msg))

    for filename in DICTIONARY_FILES:
        path = vocabulary_dir / filename
        if not path.is_file():
            issues.append(VocabularyIssue("schema", f"missing dictionary file: {path}"))
            unreadable = True
            continue
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            issues.append(VocabularyIssue("schema", f"{filename}: invalid TOML: {exc}"))
            unreadable = True
            continue
        if not raw:
            issues.append(VocabularyIssue("schema", f"{filename}: dictionary has no clusters"))
            continue
        for cluster, body in raw.items():
            _load_cluster(filename, cluster, body, entries, verbs, issues)

    return entries, frozenset(verbs), issues, unreadable


def _group_uncovered(bucket: _TokenBucket, entry_set: frozenset[str]) -> _TokenBucket:
    """Fold uncovered tokens with regular inflections so inflected variants share component counts."""
    uncovered = frozenset(w for w in bucket.components if _resolve_entry(w, entry_set) is None)
    grouped = _TokenBucket()
    for word in sorted(uncovered):
        root = next((base for base in _inflection_bases(word) if base in uncovered), word)
        grouped.components[root].update(bucket.components[word])
        for ex in bucket.examples[word]:
            if ex not in grouped.examples[root] and len(grouped.examples[root]) < 4:
                grouped.examples[root].append(ex)
    return grouped


def check_vocabulary(
    vocabulary_dir: Path = DEFAULT_VOCABULARY_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path | None = None,
) -> list[VocabularyIssue]:
    """Run forward, reverse, and hygiene checks and return every violation."""
    resolved_root = repo_root if repo_root is not None else manifest_path.resolve().parent
    entries, verb_entries, issues, unreadable = _load_dictionaries(vocabulary_dir)
    if unreadable:
        return issues
    if not manifest_path.is_file():
        return [*issues, VocabularyIssue("schema", f"manifest does not exist: {manifest_path}")]

    try:
        words, leading_raw, manifest_errors = _scan_repo(manifest_path, resolved_root)
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        return [*issues, VocabularyIssue("schema", f"invalid manifest {manifest_path.name}: {exc}")]
    issues.extend(VocabularyIssue("schema", msg) for msg in manifest_errors)

    entry_set = frozenset(entries)
    used_entries = {m for word in words.components if (m := _resolve_entry(word, entry_set)) is not None}

    leading = _group_uncovered(leading_raw, verb_entries)
    for lead, comps in sorted(leading.components.items()):
        if len(comps) >= MIN_LEADING_VERB_COMPONENTS:
            extra = " (defined in terms.toml, not verbs.toml)" if _resolve_entry(lead, entry_set) is not None else ""
            issues.append(
                VocabularyIssue(
                    "leading_word",
                    f"leading function word {lead!r} crosses {len(comps)} components "
                    f"({', '.join(sorted(comps))}; e.g. {', '.join(leading.examples[lead])}){extra} — "
                    f"search vocabulary/{VERBS_FILENAME} to reuse an existing verb, or add a concise definition",
                )
            )

    shared = _group_uncovered(words, entry_set)
    for word, comps in sorted(shared.components.items()):
        if len(comps) >= MIN_SHARED_WORD_COMPONENTS:
            issues.append(
                VocabularyIssue(
                    "shared_word",
                    f"shared word {word!r} crosses {len(comps)} components "
                    f"({', '.join(sorted(comps))}; e.g. {', '.join(shared.examples[word])}) — "
                    "search vocabulary/*.toml to reuse an existing term, or add a concise definition",
                )
            )

    for term, (filename, cluster) in sorted(entries.items()):
        if term not in used_entries:
            msg = f"{filename} [{cluster}].{term} is no longer used in production code — remove the stale entry"
            issues.append(VocabularyIssue("stale_entry", msg))
    return issues


def format_report(
    vocabulary_dir: Path = DEFAULT_VOCABULARY_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path | None = None,
) -> str:
    """Render an empirical cross-component vocabulary inventory for auditing or seeding."""
    resolved_root = repo_root if repo_root is not None else manifest_path.resolve().parent
    words, leading_raw, _ = _scan_repo(manifest_path, resolved_root)
    entry_set: frozenset[str] = frozenset()
    verb_entries: frozenset[str] = frozenset()
    if vocabulary_dir.is_dir():
        entries, loaded_verbs, _, unreadable = _load_dictionaries(vocabulary_dir)
        if not unreadable:
            entry_set, verb_entries = frozenset(entries), loaded_verbs

    leading = _group_uncovered(leading_raw, verb_entries)
    shared = _group_uncovered(words, entry_set)
    lead_rows = sorted(
        ((w, c) for w, c in leading.components.items() if len(c) >= MIN_LEADING_VERB_COMPONENTS),
        key=lambda item: (-len(item[1]), item[0]),
    )
    shared_rows = sorted(
        ((w, c) for w, c in shared.components.items() if len(c) >= MIN_SHARED_WORD_COMPONENTS),
        key=lambda item: (-len(item[1]), item[0]),
    )
    near_min = MIN_SHARED_WORD_COMPONENTS - 1
    near_rows = sorted(w for w, c in shared.components.items() if len(c) == near_min)

    lines = [
        f"Total distinct tokens across declared identifiers: {len(words.components)}",
        f"Uncovered leading function words (>= {MIN_LEADING_VERB_COMPONENTS} components): {len(lead_rows)}",
        f"Uncovered shared identifier words (>= {MIN_SHARED_WORD_COMPONENTS} components): {len(shared_rows)}",
        "",
        f"=== Uncovered Leading Function Words (>= {MIN_LEADING_VERB_COMPONENTS} components) ===",
        *(f"  {w:<18} ({len(c):2d} comps)  {', '.join(leading.examples[w])}" for w, c in lead_rows),
        "",
        f"=== Uncovered Shared Identifier Words (>= {MIN_SHARED_WORD_COMPONENTS} components) ===",
        *(f"  {w:<18} ({len(c):2d} comps)  {', '.join(shared.examples[w])}" for w, c in shared_rows),
        "",
        f"=== Borderline Shared Words (exactly {near_min} components: {len(near_rows)}) ===",
        *(["  " + ", ".join(near_rows)] if near_rows else []),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Piper Loader Rust + Python vocabulary dictionaries.")
    parser.add_argument("--vocabulary-dir", type=Path, default=DEFAULT_VOCABULARY_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", action="store_true", help="Print empirical cross-component vocabulary inventory.")
    args = parser.parse_args(argv)

    if args.report:
        sys.stdout.write(format_report(args.vocabulary_dir, args.manifest))
        return 0

    issues = check_vocabulary(args.vocabulary_dir, args.manifest)
    if issues:
        for issue in issues:
            sys.stderr.write(f"[vocabulary:{issue.category}] {issue.message}\n")
        sys.stderr.write(
            f"\nFound {len(issues)} vocabulary issue(s). "
            "Check vocabulary/*.toml to reuse an existing canonical term before adding a new one.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
