"""Verify Piper Loader's shared Rust + Python vocabulary against ``architecture.toml``.

Lightweight bi-directional sign-off tripwire driven by ``vocabulary/*.toml``:
- Validates TOML structure, single-line definitions, alphabetical cluster ordering, and uniqueness
- Maps every production Python (`.py`/`.pyi`) and Rust (`.rs`) file to its ``architecture.toml`` component
- Forward check 1: flags any leading word on non-``_``-private functions/methods crossing 2+ components
  not defined in ``vocabulary/verbs.toml`` (exempting Rust ``as``/``from``/``into``/``to`` conversions,
  Rust ``&self -> T`` and ``.pyi`` ``(self) -> T`` getters, and standard Python/PyTorch noun methods)
- Forward check 2: flags any non-``_``-private module/class/function/method/type declaration token
  crossing 3+ components not defined in ``vocabulary/*.toml`` (excluding function parameter names,
  local attributes, ``_``-private helpers, and common English stop-words)
- Reverse check: flags any dictionary entry no longer used anywhere across all declared production tokens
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

_REPO_ROOT_STR = str(Path(__file__).resolve().parents[1])
if __package__ in {None, ""} and _REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_STR)

from tools._scan import (  # noqa: E402
    DEFAULT_MANIFEST,
    REPO_ROOT,
    RUST_BRACKETS,
    discover_source_files,
    find_token,
    load_source_layout,
    map_files_to_components,
    skip_cfg_test_item,
    skip_group,
    skip_rust_attrs,
    skip_rust_qualifiers,
    tokenize_rust,
)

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
_PY_NON_INSTANCE_DECORATORS: frozenset[str] = frozenset({"staticmethod", "classmethod"})
# Standard Python mapping/PyTorch/collection zero-arg noun methods exempt from leading-verb checks.
_STANDARD_NOUN_METHODS: frozenset[str] = frozenset({"numel", "keys", "values", "items", "live_ids"})

# Common English prepositions, conjunctions, and generic quantifiers that carry no domain-specific
# meaning and should not force stop-word entries into vocabulary/terms.toml.
_SHARED_WORD_STOP_WORDS: frozenset[str] = frozenset({
    "all", "and", "as", "at", "by", "first", "for", "from", "if", "in",
    "into", "new", "next", "no", "not", "of", "on", "only", "or", "per",
    "seen", "the", "to", "up", "with",
})

# Standard Rust traits whose method names are pinned by the Rust standard library.
_RUST_STD_TRAITS: frozenset[str] = frozenset({
    "AsMut", "AsRef", "Clone", "Copy", "Debug", "Default", "Deref", "DerefMut",
    "Display", "Drop", "Eq", "Error", "From", "Hash", "Into", "IntoIterator",
    "Iterator", "Ord", "PartialEq", "PartialOrd", "Send", "Sync", "TryFrom", "TryInto",
})
_RUST_EXEMPT_LEADING_FNS: frozenset[str] = frozenset({"new"}) | _STANDARD_NOUN_METHODS
_RUST_CONVERSION_PREFIXES: frozenset[str] = frozenset({"as", "from", "into", "to"})
_RUST_PYO3_SKIP_LEADING_ATTRS: frozenset[str] = frozenset({"getter", "setter", "new"})
_RUST_DECL_KEYWORDS: frozenset[str] = frozenset({"struct", "enum", "trait", "type", "const", "static"})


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
    required_words: _TokenBucket
    required_leading: _TokenBucket
    all_words: _TokenBucket

    def word(self, ident: str, *, required: bool = True) -> None:
        tokens = split_identifier(ident)
        for token in tokens:
            self.all_words.add(token, self.component, ident)
        if required and not ident.startswith("_") and not _is_dunder(ident):
            for token in tokens:
                self.required_words.add(token, self.component, ident)

    def lead(self, fn_name: str) -> None:
        if fn_name.startswith("_") or _is_dunder(fn_name):
            return
        if tokens := split_identifier(fn_name):
            self.required_leading.add(tokens[0], self.component, f"{self.rel_posix}:{fn_name}")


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


# --- Rust declaration extractor (shared token stream from tools/_scan.py) -----


def _extract_rust_named_fields(tokens: list[str]) -> list[str]:
    """Extract parameter or struct-field identifiers immediately preceding top-level ``:``."""
    names: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        end = find_token(tokens, i, frozenset({","}), angles=True)
        j, is_cfg_test = skip_rust_attrs(tokens, i)
        if not is_cfg_test and j < end:
            colon = find_token(tokens, j, frozenset({":", ","}), angles=True)
            if j < colon < end and tokens[colon - 1].isidentifier() and tokens[colon - 1] not in {"self", "_"}:
                names.append(tokens[colon - 1])
        i = end + 1
    return names


def _extract_rust_enum_members(tokens: list[str]) -> list[str]:
    """Extract enum variant names and struct-variant field names, safely skipping discriminants."""
    names: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        i, is_cfg_test = skip_rust_attrs(tokens, i)
        if i >= n:
            break
        if tokens[i].isidentifier():
            if not is_cfg_test:
                names.append(tokens[i])
            i += 1
            if i < n and tokens[i] == "{":
                end = skip_group(tokens, i)
                if not is_cfg_test:
                    names.extend(_extract_rust_named_fields(tokens[i + 1 : end - 1]))
                i = end
        while i < n and tokens[i] != ",":
            if tokens[i] in RUST_BRACKETS:
                i = skip_group(tokens, i)
            elif tokens[i] == "::" and i + 1 < n and tokens[i + 1] == "<":
                i = skip_group(tokens, i + 1)
            else:
                i += 1
        i += 1
    return names


def _is_rust_std_trait_impl(tokens: list[str], impl_pos: int, brace_pos: int) -> bool:
    j = impl_pos + 1
    if j < brace_pos and tokens[j] == "<":
        j = skip_group(tokens, j)
    if j < brace_pos and tokens[j] == "!":
        j += 1
    for_pos = find_token(tokens, j, frozenset({"for", "where", "{"}), angles=True)
    if for_pos >= brace_pos or tokens[for_pos] != "for":
        return False
    path_end = find_token(tokens, j, frozenset({"<", "for"}), angles=False)
    idents = [t for t in tokens[j:path_end] if t.isidentifier()]
    return bool(idents) and idents[-1] in _RUST_STD_TRAITS


def _is_rust_infallible_getter(tokens: list[str], rp: int, param_toks: list[str]) -> bool:
    """Return True for ``fn name(&self) -> T`` zero-arg non-unit, non-Result accessors."""
    if param_toks not in (["&", "self"], ["&", "self", ","]) or rp >= len(tokens) or tokens[rp] != "->":
        return False
    ret = tokens[rp + 1 : find_token(tokens, rp + 1, frozenset({"{", ";", "where"}), angles=True)]
    return bool(ret) and ret != ["(", ")"] and not any(t.isidentifier() and t.endswith("Result") for t in ret)


def _consume_rust_fn(
    tokens: list[str], j: int, attrs: set[str], in_std: bool, rec: _FileRecorder
) -> tuple[int, bool] | None:
    n = len(tokens)
    if j + 1 >= n or not tokens[j + 1].isidentifier():
        return None
    fn_name = tokens[j + 1]
    k = skip_group(tokens, j + 2) if j + 2 < n and tokens[j + 2] == "<" else j + 2
    if k >= n or tokens[k] != "(":
        return None
    rp = skip_group(tokens, k)
    param_toks = tokens[k + 1 : rp - 1]
    if not _is_dunder(fn_name) and not in_std:
        rec.word(fn_name)
        lead_tokens = split_identifier(fn_name)
        is_conversion = bool(lead_tokens) and lead_tokens[0] in _RUST_CONVERSION_PREFIXES
        if not (
            fn_name in _RUST_EXEMPT_LEADING_FNS
            or is_conversion
            or bool(attrs & _RUST_PYO3_SKIP_LEADING_ATTRS)
            or _is_rust_infallible_getter(tokens, rp, param_toks)
        ):
            rec.lead(fn_name)
    for pname in _extract_rust_named_fields(param_toks):
        rec.word(pname, required=False)
    return rp, False


def _consume_rust_type_decl(tokens: list[str], j: int, rec: _FileRecorder) -> tuple[int, bool] | None:
    n, kw = len(tokens), tokens[j]
    k = j + 2 if (kw == "static" and j + 1 < n and tokens[j + 1] == "mut") else j + 1
    if k >= n or not tokens[k].isidentifier():
        return None
    decl_name = tokens[k]
    decl_public = not decl_name.startswith("_")
    rec.word(decl_name, required=decl_public)
    k = skip_group(tokens, k + 1) if k + 1 < n and tokens[k + 1] == "<" else k + 1
    if kw == "struct" and k < n and tokens[k] == "(":
        return skip_group(tokens, k), False
    if kw in {"struct", "enum"}:
        stop = find_token(tokens, k, frozenset({"{", ";"}), angles=True)
        if stop < n and tokens[stop] == "{":
            end = skip_group(tokens, stop)
            extract = _extract_rust_named_fields if kw == "struct" else _extract_rust_enum_members
            for member in extract(tokens[stop + 1 : end - 1]):
                rec.word(member, required=decl_public)
            return end, True
        return stop, False
    return k, False


def _scan_rust_decl(
    tokens: list[str], j: int, attrs: set[str], in_std: bool, rec: _FileRecorder
) -> tuple[int, bool] | None:
    n, kw = len(tokens), tokens[j]
    if kw == "extern" and j + 1 < n and tokens[j + 1] == "{":
        return skip_group(tokens, j + 1), True
    if kw == "macro_rules" and j + 2 < n and tokens[j + 1] == "!" and tokens[j + 2].isidentifier():
        rec.word(tokens[j + 2])
        body = j + 3
        return (skip_group(tokens, body) if body < n and tokens[body] in RUST_BRACKETS else body), True
    if kw == "fn":
        return _consume_rust_fn(tokens, j, attrs, in_std, rec)
    if kw in _RUST_DECL_KEYWORDS:
        return _consume_rust_type_decl(tokens, j, rec)
    return None


def _scan_rust_source(source: str, rec: _FileRecorder) -> None:
    """Tokenize and extract declared Rust identifiers and leading fn names from one ``.rs`` file."""
    tokens = tokenize_rust(source)
    n, i, brace_depth = len(tokens), 0, 0
    impl_stack: list[tuple[int, bool]] = []
    pending_attrs: set[str] = set()
    at_item_start = True

    while i < n:
        tok = tokens[i]
        if tok == "#![":
            i = skip_group(tokens, i)
            continue
        if tok == "#[":
            i, is_cfg_test = skip_rust_attrs(tokens, i, pending_attrs)
            if is_cfg_test:
                i = skip_cfg_test_item(tokens, i)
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

        if at_item_start and (j := skip_rust_qualifiers(tokens, i)) < n:
            if (
                tokens[j] == "impl"
                and (brace := find_token(tokens, j + 1, frozenset({"{", ";"}), angles=True)) < n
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


def _py_decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = set()
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _is_pyi_getter(fn: ast.FunctionDef | ast.AsyncFunctionDef, dec_names: set[str]) -> bool:
    """Return True for ``.pyi`` zero-arg non-None instance getters (symmetric with Rust ``&self -> T``)."""
    if dec_names & _PY_NON_INSTANCE_DECORATORS:
        return False
    pos = (*fn.args.posonlyargs, *fn.args.args)
    if (
        len(pos) != 1
        or pos[0].arg != "self"
        or fn.args.kwonlyargs
        or fn.args.vararg is not None
        or fn.args.kwarg is not None
    ):
        return False
    ret = fn.returns
    if ret is None:
        return False
    if isinstance(ret, ast.Constant) and ret.value is None:
        return False
    return not (isinstance(ret, ast.Name) and ret.id == "None")


def _self_attr(target: ast.expr) -> str | None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
        and not _is_dunder(target.attr)
    ):
        return target.attr
    return None


def _record_py_fn_args(node: ast.FunctionDef | ast.AsyncFunctionDef, rec: _FileRecorder) -> None:
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        if arg.arg not in {"self", "cls"}:
            rec.word(arg.arg, required=False)
    for extra in (node.args.vararg, node.args.kwarg):
        if extra is not None:
            rec.word(extra.arg, required=False)


def _record_py_liveness(node: ast.AST, rec: _FileRecorder) -> None:
    """Record all declared identifiers inside a function or control-flow subtree for liveness only."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _is_dunder(sub.name):
                rec.word(sub.name, required=False)
            _record_py_fn_args(sub, rec)
        elif isinstance(sub, ast.ClassDef):
            rec.word(sub.name, required=False)
        elif isinstance(sub, ast.TypeAlias):
            rec.word(sub.name.id, required=False)
        elif isinstance(sub, ast.AnnAssign):
            name = sub.target.id if isinstance(sub.target, ast.Name) else _self_attr(sub.target)
            if name is not None and not _is_dunder(name):
                rec.word(name, required=False)
        elif isinstance(sub, ast.Assign):
            for target in sub.targets:
                if (attr := _self_attr(target)) is not None:
                    rec.word(attr, required=False)


def _scan_py_scope(
    stmts: list[ast.stmt],
    rec: _FileRecorder,
    *,
    in_class: bool,
    is_public: bool,
    is_stub: bool,
) -> None:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pub_fn = is_public and not node.name.startswith("_")
            if not _is_dunder(node.name):
                rec.word(node.name, required=pub_fn)
                dec_names = _py_decorator_names(node)
                is_exempt = in_class and (
                    node.name in _STANDARD_NOUN_METHODS or (is_stub and _is_pyi_getter(node, dec_names))
                )
                if pub_fn and not (dec_names & _PY_PROPERTY_DECORATORS) and not is_exempt:
                    rec.lead(node.name)
            _record_py_fn_args(node, rec)
            for body_stmt in node.body:
                _record_py_liveness(body_stmt, rec)
        elif isinstance(node, ast.ClassDef):
            pub_cls = is_public and not node.name.startswith("_")
            rec.word(node.name, required=pub_cls)
            _scan_py_scope(node.body, rec, in_class=True, is_public=pub_cls, is_stub=is_stub)
        elif isinstance(node, ast.TypeAlias):
            rec.word(node.name.id, required=is_public)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not _is_dunder(node.target.id):
            rec.word(node.target.id, required=is_public)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and not _is_dunder(target.id):
                    rec.word(target.id, required=is_public)
        else:
            _record_py_liveness(node, rec)


def _scan_python_source(source: str, rec: _FileRecorder, *, is_stub: bool = False) -> None:
    tree = ast.parse(source, filename=rec.rel_posix)
    _scan_py_scope(tree.body, rec, in_class=False, is_public=True, is_stub=is_stub)


# --- Dictionary loading, checking, and reporting ------------------------------


def _scan_repo(
    manifest_path: Path, repo_root: Path
) -> tuple[_TokenBucket, _TokenBucket, _TokenBucket, list[str]]:
    layout = load_source_layout(manifest_path)
    py_files, ffi_files, core_files = discover_source_files(layout, repo_root)
    mapped, manifest_errors = map_files_to_components(
        [*py_files, *ffi_files, *core_files], layout.component_paths, repo_root
    )
    required_words, required_leading, all_words = _TokenBucket(), _TokenBucket(), _TokenBucket()
    for path, rel_posix, component in mapped:
        rec = _FileRecorder(rel_posix, component, required_words, required_leading, all_words)
        source = path.read_text(encoding="utf-8")
        if path.suffix in {".py", ".pyi"}:
            _scan_python_source(source, rec, is_stub=path.suffix == ".pyi")
        elif path.suffix == ".rs":
            _scan_rust_source(source, rec)
    return required_words, required_leading, all_words, manifest_errors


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


def _group_uncovered(
    bucket: _TokenBucket,
    entry_set: frozenset[str],
    ignored: frozenset[str] = frozenset(),
) -> _TokenBucket:
    """Fold uncovered tokens with regular inflections so inflected variants share component counts."""
    uncovered = frozenset(
        w for w in bucket.components if w not in ignored and _resolve_entry(w, entry_set) is None
    )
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
        required_words, leading_raw, all_words, manifest_errors = _scan_repo(manifest_path, resolved_root)
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        return [*issues, VocabularyIssue("schema", f"invalid manifest {manifest_path.name}: {exc}")]
    issues.extend(VocabularyIssue("schema", msg) for msg in manifest_errors)

    entry_set = frozenset(entries)
    used_entries = {m for word in all_words.components if (m := _resolve_entry(word, entry_set)) is not None}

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

    shared = _group_uncovered(required_words, entry_set, ignored=_SHARED_WORD_STOP_WORDS)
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
    required_words, leading_raw, _, _ = _scan_repo(manifest_path, resolved_root)
    entry_set: frozenset[str] = frozenset()
    verb_entries: frozenset[str] = frozenset()
    if vocabulary_dir.is_dir():
        entries, loaded_verbs, _, unreadable = _load_dictionaries(vocabulary_dir)
        if not unreadable:
            entry_set, verb_entries = frozenset(entries), loaded_verbs

    leading = _group_uncovered(leading_raw, verb_entries)
    shared = _group_uncovered(required_words, entry_set, ignored=_SHARED_WORD_STOP_WORDS)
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
        f"Total distinct tokens across non-private declarations: {len(required_words.components)}",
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
