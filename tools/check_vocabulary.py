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
from dataclasses import dataclass
from pathlib import Path, PurePath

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
    ("NVMe", "_nvme_"),
    ("ROCm", "_rocm_"),
    ("MoE", "_moe_"),
    ("LoRA", "_lora_"),
    ("PyTorch", "_pytorch_"),
    ("DirectIO", "_direct_io_"),
)

_EXPLICIT_PLURALS: dict[str, str] = {
    "axes": "axis",
    "ids": "id",
    "indices": "index",
}

_PY_PROPERTY_DECORATORS: frozenset[str] = frozenset({"property", "cached_property", "setter", "deleter"})
_CLOSE_BRACKET: dict[str, str] = {"(": ")", "[": "]", "{": "}"}

# Standard Rust traits whose method names are pinned by the Rust standard library.
_RUST_STD_TRAITS: frozenset[str] = frozenset(
    {
        "AsMut",
        "AsRef",
        "Clone",
        "Copy",
        "Debug",
        "Default",
        "Deref",
        "DerefMut",
        "Display",
        "Drop",
        "Eq",
        "Error",
        "From",
        "Hash",
        "Into",
        "IntoIterator",
        "Iterator",
        "Ord",
        "PartialEq",
        "PartialOrd",
        "Send",
        "Sync",
        "TryFrom",
        "TryInto",
    }
)

# Rust language-pinned constructor / trait method names exempt from leading-verb enforcement.
_RUST_EXEMPT_LEADING_FNS: frozenset[str] = frozenset({"new"})

_RUST_CHAR_LITERAL_RE = re.compile(r"b?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^'\\\n])'")
_RUST_CFG_TEST_RE = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_RUST_SEMI_ITEM_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?(?:use|static|type|const(?!\s+(?:unsafe\s+|extern\s+)*fn\b))\b"
)
_RUST_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RUST_FN_PREFIX_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_RUST_TYPE_DECL_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?"
    r"(struct|enum|trait|type|const(?!\s+(?:unsafe\s+|extern\s+)*fn\b)|static(?:\s+mut)?)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
_RUST_IMPL_RE = re.compile(r"(?:unsafe\s+)?impl\b")
_RUST_EXTERN_BLOCK_RE = re.compile(r"(?:unsafe\s+)?extern\s+\{")
_RUST_MACRO_RULES_RE = re.compile(r"macro_rules!\s+([A-Za-z_][A-Za-z0-9_]*)")
_RUST_FIELD_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:")
_RUST_PARAM_IDENT_RE = re.compile(r"(?:(?:ref|mut)\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*$")
_RUST_RESULT_RET_RE = re.compile(r"Result(?:\s*<|$)")
_RUST_PYO3_SKIP_LEADING_ATTRS: frozenset[str] = frozenset({"getter", "setter", "new"})


@dataclass(frozen=True)
class VocabularyIssue:
    """Single actionable violation found by the vocabulary check."""

    category: str
    message: str


@dataclass(frozen=True)
class _ManifestLayout:
    python_root: str
    rust_core_root: str
    rust_ffi_root: str
    component_paths: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class _SourceScan:
    all_words: frozenset[str]
    word_components: dict[str, set[str]]
    word_examples: dict[str, list[str]]
    leading_components: dict[str, set[str]]
    leading_examples: dict[str, list[str]]
    manifest_errors: tuple[str, ...]


def split_identifier(name: str) -> list[str]:
    """Split a snake_case or CamelCase identifier into normalized lowercase tokens."""
    normalized = name
    for compound, replacement in _MIXED_CASE_TOKENS:
        if compound in normalized:
            normalized = normalized.replace(compound, replacement)
    tokens: list[str] = []
    for part in normalized.split("_"):
        if not part:
            continue
        for match in _CAMEL_TOKEN_RE.findall(part):
            tokens.append(match.lower())
    return tokens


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
    if word in entries:
        return word
    for base in _inflection_bases(word):
        if base in entries:
            return base
    return None


def _is_ignored(word: str) -> bool:
    return len(word) < 2 or word.isdigit()


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


# --- Manifest & file discovery ------------------------------------------------


def _require_manifest_str(raw: dict[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip("/"):
        raise ValueError(f"architecture.toml: '{key}' must be a non-empty string")
    return value.strip("/")


def _load_manifest_layout(manifest_path: Path) -> _ManifestLayout:
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    components_raw = raw.get("components", {})
    if not isinstance(components_raw, dict):
        raise ValueError("architecture.toml: [components] must be a table")
    component_paths: dict[str, tuple[str, ...]] = {}
    for name, body in components_raw.items():
        if not isinstance(body, dict):
            raise ValueError(f"architecture.toml [components.{name}]: must be a table")
        has_path, has_paths = "path" in body, "paths" in body
        if has_path == has_paths:
            raise ValueError(f"architecture.toml [components.{name}]: set exactly one of 'path' or 'paths'")
        if has_path:
            path_val = body["path"]
            if not isinstance(path_val, str) or not path_val.strip("/"):
                raise ValueError(f"architecture.toml [components.{name}]: 'path' must be a non-empty string")
            component_paths[name] = (path_val.strip("/"),)
        else:
            paths_val = body["paths"]
            if (
                not isinstance(paths_val, list)
                or not paths_val
                or not all(isinstance(p, str) and p.strip("/") for p in paths_val)
            ):
                raise ValueError(f"architecture.toml [components.{name}]: 'paths' must be a non-empty list of strings")
            component_paths[name] = tuple(p.strip("/") for p in paths_val)
    return _ManifestLayout(
        python_root=_require_manifest_str(raw, "python_root"),
        rust_core_root=_require_manifest_str(raw, "rust_core_root"),
        rust_ffi_root=_require_manifest_str(raw, "rust_ffi_root"),
        component_paths=component_paths,
    )


def _is_rust_test_path(rel: PurePath) -> bool:
    return rel.name == "tests.rs" or "tests" in rel.parts[:-1]


def _discover_rust_crate(crate_dir: Path, *, include_lib: bool) -> list[Path]:
    if not crate_dir.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(crate_dir.rglob("*.rs")):
        rel = path.relative_to(crate_dir)
        if (include_lib or rel.as_posix() != "lib.rs") and not _is_rust_test_path(rel):
            out.append(path)
    return out


def _map_files_to_components(
    layout: _ManifestLayout, repo_root: Path
) -> tuple[list[tuple[Path, str, str]], tuple[str, ...]]:
    """Return ``([(path, rel_posix, component)], manifest_errors)``."""
    py_dir = repo_root / layout.python_root
    py_files = sorted((*py_dir.rglob("*.py"), *py_dir.rglob("*.pyi"))) if py_dir.is_dir() else []
    ffi_files = _discover_rust_crate(repo_root / layout.rust_ffi_root, include_lib=True)
    core_files = _discover_rust_crate(repo_root / layout.rust_core_root, include_lib=False)

    mapped: list[tuple[Path, str, str]] = []
    manifest_errors: list[str] = []
    for path in (*py_files, *ffi_files, *core_files):
        rel = path.relative_to(repo_root).as_posix()
        matched = [
            cname
            for cname, paths in layout.component_paths.items()
            if any(rel == spec or rel.startswith(f"{spec}/") for spec in paths)
        ]
        if not matched:
            manifest_errors.append(f"unregistered source file in architecture.toml: {rel}")
        elif len(matched) > 1:
            manifest_errors.append(
                f"ambiguous ownership in architecture.toml for {rel}: matched {', '.join(sorted(matched))}"
            )
        else:
            mapped.append((path, rel, matched[0]))
    return mapped, tuple(manifest_errors)


# --- Rust lexical stripping & declaration extraction --------------------------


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
    """Replace Rust comments and string/char literals with whitespace while preserving layout."""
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
        elif src[i] in {"b", "c"} and i + 1 < n and src[i + 1] == '"' and _is_word_boundary_before(src, i):
            i, repl = _skip_rust_string(src, i + 1)
            out.append(repl)
        elif src[i] == '"':
            i, repl = _skip_rust_string(src, i)
            out.append(repl)
        elif (
            (src[i] == "'" or (src[i] == "b" and _is_word_boundary_before(src, i)))
            and (cm := _RUST_CHAR_LITERAL_RE.match(src, i)) is not None
        ):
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
    """Remove items annotated with ``#[cfg(test)]``."""
    out: list[str] = []
    pos = 0
    for match in _RUST_CFG_TEST_RE.finditer(code):
        if match.start() < pos:
            continue
        out.append(code[pos : match.start()])
        pos = _skip_rust_item(code, match.end())
    out.append(code[pos:])
    return "".join(out)


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    paren = 0
    bracket = 0
    brace = 0
    angle = 0
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "<":
            angle += 1
        elif ch == ">" and not (i > 0 and text[i - 1] in {"-", "="}) and angle > 0:
            angle -= 1
        elif ch == sep and paren == 0 and bracket == 0 and brace == 0 and angle == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def _skip_rust_angles(code: str, start: int) -> int:
    """Skip a balanced ``<...>`` generic list, ignoring ``->``/``=>`` and nested brackets."""
    depth = 1
    i = start + 1
    n = len(code)
    while i < n and depth > 0:
        ch = code[i]
        if ch in _CLOSE_BRACKET:
            i = _skip_balanced(code, i, ch, _CLOSE_BRACKET[ch])
            continue
        if ch == "<":
            depth += 1
        elif ch == ">" and code[i - 1] not in {"-", "="}:
            depth -= 1
        i += 1
    return i


def _find_rust_impl_brace(code: str, start: int) -> int | None:
    """Locate the opening ``{`` of an ``impl`` block, aborting on top-level ``;``."""
    i = start
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "{":
            return i
        if ch == ";":
            return None
        if ch in {"(", "["}:
            i = _skip_balanced(code, i, ch, _CLOSE_BRACKET[ch])
            continue
        if ch == "<":
            i = _skip_rust_angles(code, i)
            continue
        i += 1
    return None


def _is_word_boundary_before(code: str, pos: int) -> bool:
    return pos == 0 or not (code[pos - 1].isalnum() or code[pos - 1] == "_")


def _matches_keyword_at(code: str, pos: int, word: str) -> bool:
    end = pos + len(word)
    return (
        code[pos:end] == word
        and _is_word_boundary_before(code, pos)
        and (end == len(code) or not (code[end].isalnum() or code[end] == "_"))
    )


def _strip_rust_generics(code: str, pos: int) -> int:
    n = len(code)
    while pos < n and code[pos].isspace():
        pos += 1
    if pos < n and code[pos] == "<":
        return _skip_rust_angles(code, pos)
    return pos


def _extract_rust_fn_params(params_text: str) -> list[str]:
    names: list[str] = []
    for raw in _split_top_level(params_text, ","):
        param = raw.strip()
        if not param:
            continue
        # Strip leading attributes on parameters (e.g. `#[allow(...)] x: T`).
        while param.startswith("#["):
            end = _skip_balanced(param, 1, "[", "]")
            param = param[end:].lstrip()
        colon_parts = _split_top_level(param, ":")
        if len(colon_parts) < 2:
            # Bare `self`, `&self`, `&mut self` receiver.
            continue
        lhs = colon_parts[0].strip()
        if lhs in {"self", "mut self", "_"}:
            continue
        if (m := _RUST_PARAM_IDENT_RE.match(lhs)) is not None:
            ident = m.group(1)
            if ident not in {"self", "_"}:
                names.append(ident)
    return names


def _extract_rust_struct_fields(body: str) -> list[str]:
    names: list[str] = []
    for raw in _split_top_level(body, ","):
        part = raw.strip()
        while part.startswith("#["):
            end = _skip_balanced(part, 1, "[", "]")
            part = part[end:].lstrip()
        if (m := _RUST_FIELD_RE.match(part)) is not None:
            names.append(m.group(1))
    return names


def _extract_rust_enum_members(body: str) -> list[str]:
    names: list[str] = []
    for raw in _split_top_level(body, ","):
        part = raw.strip()
        while part.startswith("#["):
            end = _skip_balanced(part, 1, "[", "]")
            part = part[end:].lstrip()
        if (m := _RUST_IDENT_RE.match(part)) is None:
            continue
        names.append(m.group(0))
        rest = part[m.end() :].lstrip()
        if rest.startswith("{"):
            end = _skip_balanced(rest, 0, "{", "}")
            names.extend(_extract_rust_struct_fields(rest[1 : end - 1]))
    return names


def _parse_impl_std_trait(header: str) -> bool:
    """Return True if an ``impl ... {`` header implements a Rust standard-library trait."""
    # Match `impl<...> [!] TraitPath for TargetType` (top-level `for` before any `where`).
    rest = re.sub(r"^(?:unsafe\s+)?impl\b", "", header.strip()).lstrip()
    if rest.startswith("<"):
        rest = rest[_skip_rust_angles(rest, 0) :].lstrip()
    rest = rest.lstrip("!").lstrip()

    for_pos = -1
    i = 0
    n = len(rest)
    while i < n:
        ch = rest[i]
        if ch in {"(", "["}:
            i = _skip_balanced(rest, i, ch, _CLOSE_BRACKET[ch])
            continue
        if ch == "<":
            i = _skip_rust_angles(rest, i)
            continue
        if _matches_keyword_at(rest, i, "where"):
            return False
        if _matches_keyword_at(rest, i, "for"):
            for_pos = i
            break
        i += 1
    if for_pos == -1:
        return False
    before_generic = rest[:for_pos].split("<", 1)[0].strip()
    trait_leaf = before_generic.rsplit("::", 1)[-1].strip()
    return trait_leaf in _RUST_STD_TRAITS


def _parse_attr_name(attr_text: str) -> str | None:
    """Extract the leaf attribute name inside ``#[...]`` (e.g. ``pyo3::getter`` -> ``getter``)."""
    head = attr_text.split("(", 1)[0].split("=", 1)[0].strip()
    leaf = head.rsplit("::", 1)[-1].strip()
    if (m := _RUST_IDENT_RE.fullmatch(leaf)) is not None:
        return m.group(0)
    return None


def _is_rust_infallible_getter(code: str, param_end: int, raw_params: str) -> bool:
    """Return True for Rust ``fn name(&self) -> T`` zero-arg non-Result, non-unit accessors."""
    if raw_params.strip() != "&self":
        return False
    n = len(code)
    i = param_end
    while i < n and code[i].isspace():
        i += 1
    if code[i : i + 2] != "->":
        return False
    i += 2
    start = i
    depth = 0
    while i < n:
        ch = code[i]
        if ch in {"<", "(", "["}:
            depth += 1
        elif ch in {">", ")", "]"} and not (ch == ">" and i > start and code[i - 1] in {"-", "="}) and depth > 0:
            depth -= 1
        elif depth == 0 and (ch in {"{", ";"} or _matches_keyword_at(code, i, "where")):
            break
        i += 1
    ret = code[start:i].strip()
    return bool(ret) and ret != "()" and _RUST_RESULT_RET_RE.search(ret) is None


def _consume_rust_fn(
    code: str,
    fnm: re.Match[str],
    attrs: set[str],
    in_std_trait: bool,
    rel_posix: str,
    component: str,
    record_word: _WordRecorder,
    record_leading: _LeadingRecorder,
) -> int | None:
    fn_name = fnm.group(1)
    n = len(code)
    j = _strip_rust_generics(code, fnm.end())
    while j < n and code[j].isspace():
        j += 1
    if j >= n or code[j] != "(":
        return None
    param_end = _skip_balanced(code, j, "(", ")")
    raw_params = code[j + 1 : param_end - 1]
    params = _extract_rust_fn_params(raw_params)
    if not _is_dunder(fn_name):
        record_word(fn_name, component)
        skip_leading = (
            in_std_trait
            or fn_name in _RUST_EXEMPT_LEADING_FNS
            or bool(attrs & _RUST_PYO3_SKIP_LEADING_ATTRS)
            or _is_rust_infallible_getter(code, param_end, raw_params)
        )
        if not skip_leading:
            record_leading(fn_name, rel_posix, component)
    for pname in params:
        record_word(pname, component)
    return param_end


def _consume_rust_type_decl(
    code: str,
    tdm: re.Match[str],
    component: str,
    record_word: _WordRecorder,
) -> int:
    kind = tdm.group(1)
    decl_name = tdm.group(2)
    n = len(code)
    record_word(decl_name, component)
    j = _strip_rust_generics(code, tdm.end())
    if kind not in {"struct", "enum"}:
        return j
    k = j
    while k < n and code[k].isspace():
        k += 1
    if kind == "struct" and k < n and code[k] == "(":
        return _skip_balanced(code, k, "(", ")")
    while k < n:
        ch = code[k]
        if ch == "{":
            end = _skip_balanced(code, k, "{", "}")
            members = (
                _extract_rust_struct_fields(code[k + 1 : end - 1])
                if kind == "struct"
                else _extract_rust_enum_members(code[k + 1 : end - 1])
            )
            for member in members:
                record_word(member, component)
            return end
        if ch == ";":
            return k
        if ch in {"(", "["}:
            k = _skip_balanced(code, k, ch, _CLOSE_BRACKET[ch])
            continue
        if ch == "<":
            k = _skip_rust_angles(code, k)
            continue
        k += 1
    return k


def _consume_rust_macro(code: str, mac: re.Match[str], component: str, record_word: _WordRecorder) -> int:
    record_word(mac.group(1), component)
    n = len(code)
    j = mac.end()
    while j < n and code[j].isspace():
        j += 1
    if j < n and code[j] in _CLOSE_BRACKET:
        return _skip_balanced(code, j, code[j], _CLOSE_BRACKET[code[j]])
    return j


def _scan_rust_decl(
    code: str,
    i: int,
    pending_attrs: set[str],
    in_std_trait: bool,
    rel_posix: str,
    component: str,
    record_word: _WordRecorder,
    record_leading: _LeadingRecorder,
) -> int | None:
    if (ext := _RUST_EXTERN_BLOCK_RE.match(code, i)) is not None:
        pending_attrs.clear()
        return _skip_balanced(code, ext.end() - 1, "{", "}")
    if (mac := _RUST_MACRO_RULES_RE.match(code, i)) is not None:
        pending_attrs.clear()
        return _consume_rust_macro(code, mac, component, record_word)
    if (fnm := _RUST_FN_PREFIX_RE.match(code, i)) is not None:
        attrs = set(pending_attrs)
        pending_attrs.clear()
        return _consume_rust_fn(code, fnm, attrs, in_std_trait, rel_posix, component, record_word, record_leading)
    if (tdm := _RUST_TYPE_DECL_RE.match(code, i)) is not None:
        pending_attrs.clear()
        return _consume_rust_type_decl(code, tdm, component, record_word)
    return None


def _scan_rust_source(
    source: str,
    rel_posix: str,
    component: str,
    record_word: _WordRecorder,
    record_leading: _LeadingRecorder,
) -> None:
    """Extract declared Rust identifiers and leading fn names from one `.rs` file."""
    code = _strip_rust_cfg_test(_strip_rust_comments_and_strings(source))
    n = len(code)
    i = 0
    brace_depth = 0
    impl_stack: list[tuple[int, bool]] = []
    pending_attrs: set[str] = set()
    at_item_start = True

    while i < n:
        ch = code[i]
        if ch.isspace():
            i += 1
            continue
        if code[i : i + 2] == "#[":
            end = _skip_balanced(code, i + 1, "[", "]")
            if (attr_name := _parse_attr_name(code[i + 2 : end - 1])) is not None:
                pending_attrs.add(attr_name)
            i = end
            continue
        if code[i : i + 3] == "#![":
            i = _skip_balanced(code, i + 2, "[", "]")
            continue
        if ch in {"{", "}", ";"}:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
                while impl_stack and impl_stack[-1][0] >= brace_depth:
                    impl_stack.pop()
            pending_attrs.clear()
            at_item_start = True
            i += 1
            continue

        if at_item_start and _is_word_boundary_before(code, i):
            if (
                (imp := _RUST_IMPL_RE.match(code, i)) is not None
                and (brace_pos := _find_rust_impl_brace(code, imp.end())) is not None
            ):
                impl_stack.append((brace_depth, _parse_impl_std_trait(code[i:brace_pos])))
                brace_depth += 1
                pending_attrs.clear()
                at_item_start = True
                i = brace_pos + 1
                continue
            in_std_trait = bool(impl_stack) and impl_stack[-1][1] and brace_depth == impl_stack[-1][0] + 1
            if (
                next_pos := _scan_rust_decl(
                    code, i, pending_attrs, in_std_trait, rel_posix, component, record_word, record_leading
                )
            ) is not None:
                at_item_start = next_pos > 0 and code[next_pos - 1] == "}"
                i = next_pos
                continue

        at_item_start = False
        i = idm.end() if (idm := _RUST_IDENT_RE.match(code, i)) is not None else i + 1


# --- Python AST extraction ----------------------------------------------------


def _is_py_property_like(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name) and target.id in _PY_PROPERTY_DECORATORS:
            return True
        if isinstance(target, ast.Attribute) and target.attr in _PY_PROPERTY_DECORATORS:
            return True
    return False


def _iter_py_module_and_method_defs(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    defs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.append(item)
    return defs


def _extract_py_node_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if not _is_dunder(node.name):
            names.append(node.name)
        args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        names.extend(arg.arg for arg in args if arg.arg not in {"self", "cls"})
        if node.args.vararg is not None:
            names.append(node.args.vararg.arg)
        if node.args.kwarg is not None:
            names.append(node.args.kwarg.arg)
    elif isinstance(node, ast.ClassDef):
        names.append(node.name)
    elif isinstance(node, ast.TypeAlias):
        names.append(node.name.id)
    elif isinstance(node, ast.AnnAssign):
        if isinstance(node.target, ast.Name) and not _is_dunder(node.target.id):
            names.append(node.target.id)
        elif (
            isinstance(node.target, ast.Attribute)
            and isinstance(node.target.value, ast.Name)
            and node.target.value.id == "self"
            and not _is_dunder(node.target.attr)
        ):
            names.append(node.target.attr)
    elif isinstance(node, ast.Assign):
        names.extend(
            target.attr
            for target in node.targets
            if isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and not _is_dunder(target.attr)
        )
    return names


def _scan_python_source(
    source: str,
    rel_posix: str,
    component: str,
    record_word: _WordRecorder,
    record_leading: _LeadingRecorder,
) -> None:
    tree = ast.parse(source, filename=rel_posix)

    for fn in _iter_py_module_and_method_defs(tree):
        if not (_is_dunder(fn.name) or _is_py_property_like(fn)):
            record_leading(fn.name, rel_posix, component)

    scope_bodies: list[list[ast.stmt]] = [tree.body]
    scope_bodies.extend(node.body for node in ast.walk(tree) if isinstance(node, ast.ClassDef))
    for body in scope_bodies:
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and not _is_dunder(target.id):
                        record_word(target.id, component)

    for node in ast.walk(tree):
        for ident in _extract_py_node_names(node):
            record_word(ident, component)


# --- Unified scan & dictionary checks -----------------------------------------


class _WordRecorder:
    def __init__(self) -> None:
        self.all_words: set[str] = set()
        self.word_components: dict[str, set[str]] = defaultdict(set)
        self.word_examples: dict[str, list[str]] = defaultdict(list)

    def __call__(self, ident: str, component: str) -> None:
        for token in split_identifier(ident):
            if _is_ignored(token):
                continue
            self.all_words.add(token)
            self.word_components[token].add(component)
            if ident not in self.word_examples[token] and len(self.word_examples[token]) < 4:
                self.word_examples[token].append(ident)


class _LeadingRecorder:
    def __init__(self) -> None:
        self.leading_components: dict[str, set[str]] = defaultdict(set)
        self.leading_examples: dict[str, list[str]] = defaultdict(list)

    def __call__(self, fn_name: str, rel_posix: str, component: str) -> None:
        tokens = split_identifier(fn_name)
        if not tokens:
            return
        lead = tokens[0]
        if _is_ignored(lead):
            return
        self.leading_components[lead].add(component)
        example = f"{rel_posix}:{fn_name}"
        if example not in self.leading_examples[lead] and len(self.leading_examples[lead]) < 4:
            self.leading_examples[lead].append(example)


def _scan_repo(manifest_path: Path, repo_root: Path) -> _SourceScan:
    layout = _load_manifest_layout(manifest_path)
    mapped, manifest_errors = _map_files_to_components(layout, repo_root)
    record_word = _WordRecorder()
    record_leading = _LeadingRecorder()

    for path, rel_posix, component in mapped:
        source = path.read_text(encoding="utf-8")
        if path.suffix in {".py", ".pyi"}:
            _scan_python_source(source, rel_posix, component, record_word, record_leading)
        elif path.suffix == ".rs":
            _scan_rust_source(source, rel_posix, component, record_word, record_leading)

    return _SourceScan(
        all_words=frozenset(record_word.all_words),
        word_components=dict(record_word.word_components),
        word_examples=dict(record_word.word_examples),
        leading_components=dict(record_leading.leading_components),
        leading_examples=dict(record_leading.leading_examples),
        manifest_errors=manifest_errors,
    )


def _load_cluster_entries(
    filename: str,
    cluster: str,
    body: object,
    entries: dict[str, tuple[str, str]],
    verb_entries: set[str],
    issues: list[VocabularyIssue],
) -> None:
    if not isinstance(body, dict) or not body:
        issues.append(
            VocabularyIssue("schema", f"{filename} [{cluster}]: cluster must be a non-empty table of definitions")
        )
        return
    keys = list(body.keys())
    if keys != sorted(keys):
        issues.append(VocabularyIssue("hygiene", f"{filename} [{cluster}]: entries must be sorted alphabetically"))
    for term, definition in body.items():
        if _KEY_RE.match(term) is None:
            issues.append(
                VocabularyIssue(
                    "schema",
                    f"{filename} [{cluster}]: invalid term {term!r} (must be >=2 lowercase letters)",
                )
            )
            continue
        if not isinstance(definition, str) or not definition.strip() or "\n" in definition:
            issues.append(
                VocabularyIssue(
                    "schema",
                    f"{filename} [{cluster}].{term}: definition must be a non-empty single-line string",
                )
            )
            continue
        if term in entries:
            prev_file, prev_cluster = entries[term]
            issues.append(
                VocabularyIssue(
                    "duplicate",
                    f"duplicate term {term!r} in {filename} [{cluster}] "
                    f"(already defined in {prev_file} [{prev_cluster}])",
                )
            )
            continue
        entries[term] = (filename, cluster)
        if filename == VERBS_FILENAME:
            verb_entries.add(term)


def _load_dictionaries(
    vocabulary_dir: Path,
) -> tuple[dict[str, tuple[str, str]], frozenset[str], list[VocabularyIssue], bool]:
    """Load and validate ``verbs.toml`` and ``terms.toml``.

    Returns ``(entry_to_location, verb_entries, issues, has_unreadable_file)``.
    """
    issues: list[VocabularyIssue] = []
    entries: dict[str, tuple[str, str]] = {}
    verb_entries: set[str] = set()
    has_unreadable_file = False

    if vocabulary_dir.is_dir():
        for extra in sorted(path.name for path in vocabulary_dir.glob("*.toml") if path.name not in DICTIONARY_FILES):
            issues.append(
                VocabularyIssue(
                    "schema",
                    f"unexpected dictionary file {extra!r} in {vocabulary_dir} "
                    f"(expected only {', '.join(DICTIONARY_FILES)})",
                )
            )

    for filename in DICTIONARY_FILES:
        path = vocabulary_dir / filename
        if not path.is_file():
            issues.append(VocabularyIssue("schema", f"missing dictionary file: {path}"))
            has_unreadable_file = True
            continue
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            issues.append(VocabularyIssue("schema", f"{filename}: invalid TOML: {exc}"))
            has_unreadable_file = True
            continue
        if not raw:
            issues.append(VocabularyIssue("schema", f"{filename}: dictionary has no clusters"))
            continue
        for cluster, body in raw.items():
            _load_cluster_entries(filename, cluster, body, entries, verb_entries, issues)

    return entries, frozenset(verb_entries), issues, has_unreadable_file


def _group_uncovered(
    raw_components: dict[str, set[str]],
    raw_examples: dict[str, list[str]],
    entry_set: frozenset[str],
) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    """Fold uncovered non-ignored tokens with regular inflections so variants share counts."""
    uncovered = frozenset(
        word for word in raw_components if _resolve_entry(word, entry_set) is None and not _is_ignored(word)
    )
    grouped_components: dict[str, set[str]] = defaultdict(set)
    grouped_examples: dict[str, list[str]] = defaultdict(list)
    for word in sorted(uncovered):
        root_word = next((base for base in _inflection_bases(word) if base in uncovered), word)
        grouped_components[root_word].update(raw_components[word])
        for example in raw_examples[word]:
            if example not in grouped_examples[root_word] and len(grouped_examples[root_word]) < 4:
                grouped_examples[root_word].append(example)
    return dict(grouped_components), dict(grouped_examples)


def check_vocabulary(
    vocabulary_dir: Path = DEFAULT_VOCABULARY_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path | None = None,
) -> list[VocabularyIssue]:
    """Run forward, reverse, and hygiene checks and return every violation."""
    resolved_root = repo_root if repo_root is not None else manifest_path.resolve().parent
    entries, verb_entries, issues, has_unreadable_file = _load_dictionaries(vocabulary_dir)
    if has_unreadable_file:
        return issues
    if not manifest_path.is_file():
        issues.append(VocabularyIssue("schema", f"manifest does not exist: {manifest_path}"))
        return issues

    entry_set = frozenset(entries)
    try:
        scan = _scan_repo(manifest_path, resolved_root)
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        issues.append(VocabularyIssue("schema", f"invalid manifest {manifest_path.name}: {exc}"))
        return issues
    for msg in scan.manifest_errors:
        issues.append(VocabularyIssue("schema", msg))

    used_entries = {
        matched for word in scan.all_words if (matched := _resolve_entry(word, entry_set)) is not None
    }

    # Forward check 1: leading function/method words across 2+ components MUST be in verbs.toml.
    leading_components, leading_examples = _group_uncovered(
        scan.leading_components, scan.leading_examples, verb_entries
    )
    for lead, comps in sorted(leading_components.items()):
        if len(comps) < MIN_LEADING_VERB_COMPONENTS:
            continue
        examples = ", ".join(leading_examples[lead])
        extra = " (defined in terms.toml, not verbs.toml)" if _resolve_entry(lead, entry_set) is not None else ""
        issues.append(
            VocabularyIssue(
                "leading_word",
                f"leading function word {lead!r} crosses {len(comps)} components "
                f"({', '.join(sorted(comps))}; e.g. {examples}){extra} — search vocabulary/{VERBS_FILENAME} "
                "to reuse an existing verb, or add a concise definition if genuinely new",
            )
        )

    # Forward check 2: declared identifier words across 3+ components must be in verbs.toml or terms.toml.
    shared_components, shared_examples = _group_uncovered(
        scan.word_components, scan.word_examples, entry_set
    )
    for word, comps in sorted(shared_components.items()):
        if len(comps) < MIN_SHARED_WORD_COMPONENTS:
            continue
        examples = ", ".join(shared_examples[word])
        issues.append(
            VocabularyIssue(
                "shared_word",
                f"shared word {word!r} crosses {len(comps)} components "
                f"({', '.join(sorted(comps))}; e.g. {examples}) — search vocabulary/*.toml "
                "to reuse an existing term, or add a concise definition if genuinely new",
            )
        )

    # Reverse check: prune dead dictionary entries no longer used in production code.
    for term, (filename, cluster) in sorted(entries.items()):
        if term not in used_entries:
            issues.append(
                VocabularyIssue(
                    "stale_entry",
                    f"{filename} [{cluster}].{term} is no longer used in production code — remove the stale entry",
                )
            )

    return issues


def format_report(
    vocabulary_dir: Path = DEFAULT_VOCABULARY_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path | None = None,
) -> str:
    """Render an empirical cross-component vocabulary inventory for auditing or seeding."""
    resolved_root = repo_root if repo_root is not None else manifest_path.resolve().parent
    scan = _scan_repo(manifest_path, resolved_root)
    if vocabulary_dir.is_dir():
        entries, verb_entries, _, unreadable = _load_dictionaries(vocabulary_dir)
        entry_set = frozenset() if unreadable else frozenset(entries)
        if unreadable:
            verb_entries = frozenset()
    else:
        entry_set = frozenset()
        verb_entries = frozenset()

    leading_comps, leading_examples = _group_uncovered(
        scan.leading_components, scan.leading_examples, verb_entries
    )
    shared_comps, shared_examples = _group_uncovered(
        scan.word_components, scan.word_examples, entry_set
    )

    leading_rows = sorted(
        ((w, c) for w, c in leading_comps.items() if len(c) >= MIN_LEADING_VERB_COMPONENTS),
        key=lambda item: (-len(item[1]), item[0]),
    )
    shared_rows = sorted(
        ((w, c) for w, c in shared_comps.items() if len(c) >= MIN_SHARED_WORD_COMPONENTS),
        key=lambda item: (-len(item[1]), item[0]),
    )

    lines = [
        f"Total distinct tokens across declared identifiers: {len(scan.all_words)}",
        f"Uncovered leading function words (>= {MIN_LEADING_VERB_COMPONENTS} components): {len(leading_rows)}",
        f"Uncovered shared identifier words (>= {MIN_SHARED_WORD_COMPONENTS} components): {len(shared_rows)}",
        "",
        f"=== Uncovered Leading Function Words (>= {MIN_LEADING_VERB_COMPONENTS} components) ===",
    ]
    for word, comps in leading_rows:
        examples = ", ".join(leading_examples[word])
        lines.append(f"  {word:<18} ({len(comps):2d} comps)  {examples}")

    lines.append("")
    lines.append(f"=== Uncovered Shared Identifier Words (>= {MIN_SHARED_WORD_COMPONENTS} components) ===")
    for word, comps in shared_rows:
        examples = ", ".join(shared_examples[word])
        lines.append(f"  {word:<18} ({len(comps):2d} comps)  {examples}")

    # Also show 2-component words that are close to threshold so synonym pairs aren't hidden.
    near_min = MIN_SHARED_WORD_COMPONENTS - 1
    near_rows = sorted(w for w, c in shared_comps.items() if len(c) == near_min)
    lines.append("")
    lines.append(f"=== Borderline Shared Words (exactly {near_min} components: {len(near_rows)}) ===")
    if near_rows:
        lines.append("  " + ", ".join(near_rows))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Piper Loader Rust + Python vocabulary dictionaries.")
    parser.add_argument(
        "--vocabulary-dir",
        type=Path,
        default=DEFAULT_VOCABULARY_DIR,
        help="Path to the directory containing verbs.toml and terms.toml.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to architecture.toml defining component ownership.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print the empirical cross-component vocabulary inventory and exit 0.",
    )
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
