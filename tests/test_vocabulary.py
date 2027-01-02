"""Unit tests for the Rust + Python bi-directional vocabulary check in ``tools/check_vocabulary.py``."""

from __future__ import annotations

from pathlib import Path

from tools.check_vocabulary import check_vocabulary, format_report, main, split_identifier


def _write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_minimal_dictionaries(
    vocab_dir: Path,
    *,
    verbs: str = '[core]\nbuild = "Assemble an in-memory object."\n',
    terms: str = '[core]\nbuffer = "Staging memory buffer."\n',
) -> None:
    _write_file(vocab_dir / "verbs.toml", verbs)
    _write_file(vocab_dir / "terms.toml", terms)


def _write_minimal_manifest(repo_root: Path, components_toml: str) -> Path:
    manifest = repo_root / "architecture.toml"
    _write_file(
        manifest,
        'python_root = "src/pkg"\n'
        'rust_core_root = "crates/core/src"\n'
        'rust_ffi_root = "src"\n\n'
        f"{components_toml}\n",
    )
    return manifest


def test_repo_vocabulary_is_clean() -> None:
    assert check_vocabulary() == []
    assert main([]) == 0
    assert main(["--report"]) == 0


def test_split_identifier_preserves_mixed_case_compounds() -> None:
    assert split_identifier("NVMeDirectIOReader") == ["nvme", "direct", "io", "reader"]
    assert split_identifier("ROCmLoRAMoEPyTorch") == ["rocm", "lora", "moe", "pytorch"]
    assert split_identifier("HostStateMap") == ["host", "state", "map"]


def test_leading_word_enforces_verbs_toml_strictly_across_python_and_rust(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble an in-memory object."\nclose = "Release resources."\n',
        terms='[core]\nbuffer = "Staging buffer."\nwidget = "Widget noun only."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
[components.py_b]
path = "src/pkg/b.py"
[components.rust_a]
path = "crates/core/src/a.rs"
""",
    )

    _write_file(
        tmp_path / "src" / "pkg" / "a.py",
        """
class Alpha:
    @property
    def widget(self) -> int:
        return 1

    def __repr__(self) -> str:
        return "Alpha"

def build_buffer() -> None:
    pass

def widget_size() -> int:
    return 1

def fetch_buffer() -> None:
    pass
""",
    )
    _write_file(
        tmp_path / "src" / "pkg" / "b.py",
        """
class Beta:
    @property
    def widget(self) -> int:
        return 2

def widget_count() -> int:
    return 2
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        """
pub struct Holder;
impl Holder {
    pub fn close(&self) {}
    pub fn fetches_buffer(&self) {}
}
""",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    leading = {i.message.split("'")[1]: i.message for i in issues if i.category == "leading_word"}
    # Both `fetch` (uncovered) and `widget` (defined ONLY in terms.toml, not verbs.toml) are flagged;
    # @property `widget` and dunder `__repr__` are exempt.
    assert set(leading) == {"fetch", "widget"}
    assert "defined in terms.toml, not verbs.toml" in leading["widget"]


def test_rust_structural_exemptions_and_side_effect_enforcement(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\nstats = "Stats struct."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.ffi]
paths = ["src/lib.rs"]
[components.rust_a]
path = "crates/core/src/a.rs"
[components.rust_b]
path = "crates/core/src/b.rs"
""",
    )

    _write_file(
        tmp_path / "src" / "lib.rs",
        """
extern "C" {
    fn cudaDeviceSynchronize() -> i32;
}

pub struct PyWrapper;
impl PyWrapper {
    #[new]
    fn construct_raw() -> Self { Self }
    #[getter]
    fn stats(&self) -> usize { 0 }
}
impl Drop for PyWrapper {
    fn drop(&mut self) {}
}
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        """
pub trait Runtime {
    fn custom_op(&self);
}
pub struct Alpha {
    pub buffer: usize,
}
impl Alpha {
    pub fn new() -> Self { Self { buffer: 0 } }
    pub fn stats(&self) -> usize { self.buffer }
    pub fn drain_buffer(&self) -> Result<(), ()> { Ok(()) }
}
impl Drop for Alpha {
    fn drop(&mut self) {}
}
impl Runtime for Alpha {
    fn custom_op(&self) {}
}
#[cfg(test)]
mod tests {
    fn bogus_test_helper() {}
}
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "b.rs",
        """
pub struct Beta {
    pub buffer: usize,
}
impl Beta {
    pub fn new() -> Self { Self { buffer: 0 } }
    pub fn stats(&self) -> usize { self.buffer }
    pub fn drain_buffer(&self) {}
    pub fn build_buffer(&self) -> usize { self.buffer }
}
impl crate::a::Runtime for Beta {
    fn custom_op(&self) {}
}
""",
    )
    # Test files (`tests.rs`) must be excluded completely.
    _write_file(
        tmp_path / "crates" / "core" / "src" / "tests.rs",
        "fn bogus_test_helper() {}\n",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    leading = {i.message.split("'")[1] for i in issues if i.category == "leading_word"}
    # `drain` (Result<()> and () return) and `custom` (own trait impl) ARE flagged.
    # `new`, `drop` (std trait), `stats` (infallible &self getter + #[getter]), `construct` (#[new]),
    # `cudaDeviceSynchronize` (extern "C"), and `bogus_test_helper` (#[cfg(test)] / tests.rs) are exempt.
    assert leading == {"custom", "drain"}


def test_shared_word_three_components_inflection_and_no_false_aliasing(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\nfp = "Floating-point."\nstr = "String abbr."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
[components.py_b]
path = "src/pkg/b.py"
[components.rust_a]
path = "crates/core/src/a.rs"
""",
    )

    _write_file(
        tmp_path / "src" / "pkg" / "a.py",
        "class Alpha:\n    fps: float\n    string_a: str\n    fp: int\ndef build_gizmo(buffer: object) -> None: pass\n",
    )
    _write_file(
        tmp_path / "src" / "pkg" / "b.py",
        "class Beta:\n    gizmo: object\n    fps: float\n"
        "    string_b: str\n    str_b: str\ndef build_other() -> None: pass\n",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        "pub struct Gizmos { pub fps: u32, pub string_c: usize }\n",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    shared = {i.message.split("'")[1] for i in issues if i.category == "shared_word"}
    # `gizmo` folds with `Gizmos`; `fps` must NOT alias `fp`; `string` must NOT alias `str`.
    assert shared == {"fps", "gizmo", "string"}


def test_reverse_check_flags_stale_without_inflection_shadowing(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\nembed = "Embed verb."\n',
        terms='[core]\nbuffer = "Buffer."\nembedding = "Embedding noun."\nunused = "Dead entry."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
""",
    )
    _write_file(
        tmp_path / "src" / "pkg" / "a.py",
        "def build_buffer(embeddings: object) -> None: pass\n",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    stale = sorted(i.message for i in issues if i.category == "stale_entry")
    assert len(stale) == 2
    assert any(".embed " in msg for msg in stale)
    assert any(".unused " in msg for msg in stale)


def test_dictionary_hygiene_and_unregistered_file(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nzebra = "Z."\nalpha = "A."\n',
        terms='[core]\nalpha = "Dup."\nbad_key = "No underscores."\nmultiline = "L1\\nL2"\n',
    )
    _write_file(vocab_dir / "extra.toml", '[x]\nfoo = "bar"\n')
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
""",
    )
    _write_file(tmp_path / "src" / "pkg" / "a.py", "def alpha(zebra: int) -> None: pass\n")
    _write_file(tmp_path / "src" / "pkg" / "unregistered.py", "x = 1\n")

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    categories = {i.category for i in issues}
    assert {"hygiene", "duplicate", "schema"}.issubset(categories)
    assert any("extra.toml" in i.message for i in issues)
    assert any("sorted alphabetically" in i.message for i in issues)
    assert any("duplicate term 'alpha'" in i.message for i in issues)
    assert any("invalid term 'bad_key'" in i.message for i in issues)
    assert any("single-line string" in i.message for i in issues)
    assert any("unregistered.py" in i.message for i in issues)


def test_unparseable_toml_bails_before_source_scan(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(vocab_dir, verbs="[core\nbroken = true\n")
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
""",
    )
    _write_file(tmp_path / "src" / "pkg" / "a.py", "def bogus_a() -> None: pass\n")

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    assert len(issues) == 1
    assert issues[0].category == "schema"
    assert "invalid TOML" in issues[0].message


def test_format_report_outputs_sections(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
[components.py_b]
path = "src/pkg/b.py"
""",
    )
    _write_file(tmp_path / "src" / "pkg" / "a.py", "def fetch_widget() -> None: pass\n")
    _write_file(tmp_path / "src" / "pkg" / "b.py", "def fetch_other() -> None: pass\n")

    report = format_report(vocab_dir, manifest, tmp_path)
    assert "Uncovered Leading Function Words" in report
    assert "fetch" in report
    assert "Borderline Shared Words" in report


def test_rust_parser_edge_cases_impl_trait_generics_pointers_and_nested_fns(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.rust_a]
path = "crates/core/src/a.rs"
[components.rust_b]
path = "crates/core/src/b.rs"
[components.rust_c]
path = "crates/core/src/c.rs"
""",
    )

    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        """
pub trait Streamer {
    fn iter_items(&self) -> impl Iterator<Item = &str>;
    fn scrub_buffer(&self);
}

pub struct Wrapper<T> where T: Fn(usize) -> usize {
    pub gizmo_slot: T,
}

impl<F: Fn(&u8) -> bool> Iterator for Wrapper<F> {
    type Item = u8;
    fn next(&mut self) -> Option<u8> { None }
}

impl Drop for Wrapper<usize> {
    fn drop(&mut self) {
        fn rogue_cleanup() {}
    }
}

pub unsafe extern "C" fn launch_callback<F: Fn(usize) -> Result<(), ()>>(
    cb: F,
) -> *const PhantomPtr {
    let _s: &'static PhantomStr = "ok";
    let _b = b"bytes";
    let _c = c"cstr";
    0 as *const PhantomPtr
}
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "b.rs",
        """
pub struct Other<T> where T: Fn(usize) -> usize {
    pub gizmo_slot: T,
}

impl Other<usize> {
    #[pyo3::getter]
    pub fn ignored_prop(&self) -> Result<usize, ()> { Ok(0) }
    pub fn scrub_buffer(&self) {}
    pub fn rogue_cleanup() {}
    pub fn launch_callback() -> *const PhantomPtr {
        let _s: &'static PhantomStr = "ok";
        0 as *const PhantomPtr
    }
}
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "c.rs",
        """
pub struct Third {
    pub gizmo_slot: usize,
}
impl Third {
    #[pyo3::getter]
    pub fn ignored_prop(&self) -> Result<usize, ()> { Ok(0) }
    pub fn build_buffer(&self) -> *const PhantomPtr {
        let _s: &'static PhantomStr = "ok";
        0 as *const PhantomPtr
    }
}
""",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    leading = {i.message.split("'")[1] for i in issues if i.category == "leading_word"}
    shared = {i.message.split("'")[1] for i in issues if i.category == "shared_word"}

    # `scrub` (after `-> impl Iterator;` in trait), `launch` (generic `->` + `extern "C"`),
    # and `rogue` (nested fn inside `impl Drop::drop`) must all be detected.
    # `next` (`impl<F: Fn(&u8) -> bool> Iterator`) and `ignored` (`#[pyo3::getter]`) stay exempt.
    assert leading == {"launch", "rogue", "scrub"}
    # `gizmo` (from `struct ... where T: Fn(...) { gizmo_slot }`) crosses 3 components;
    # `*const PhantomPtr` and `&'static PhantomStr` must NOT be misparsed as declarations.
    assert "gizmo" in shared
    assert "phantom" not in shared


def test_python_class_assigns_scanned_and_dunder_annassign_ignored(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
[components.py_b]
path = "src/pkg/b.py"
[components.py_c]
path = "src/pkg/c.py"
""",
    )
    for mod in ("a", "b", "c"):
        _write_file(
            tmp_path / "src" / "pkg" / f"{mod}.py",
            """
__custom_dunder__: int = 1

class Kind:
    __slots__: tuple[str, ...] = ()
    WIDGET_KIND = "w"

def build_buffer() -> None:
    pass
""",
        )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    shared = {i.message.split("'")[1] for i in issues if i.category == "shared_word"}
    assert shared == {"kind", "widget"}


def test_malformed_manifest_and_ambiguous_ownership_report_schema_issues(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(vocab_dir)

    bad_manifest = tmp_path / "bad_architecture.toml"
    _write_file(bad_manifest, 'python_root = "src/pkg"\n[components.a]\npath = "x"\npaths = ["y"]\n')
    issues = check_vocabulary(vocab_dir, bad_manifest, tmp_path)
    assert len(issues) == 1
    assert issues[0].category == "schema"
    assert "invalid manifest" in issues[0].message

    ambiguous_manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.a]
path = "src/pkg/shared.py"
[components.b]
path = "src/pkg"
""",
    )
    _write_file(tmp_path / "src" / "pkg" / "shared.py", "def build_buffer() -> None: pass\n")
    ambig_issues = check_vocabulary(vocab_dir, ambiguous_manifest, tmp_path)
    assert any(i.category == "schema" and "ambiguous ownership" in i.message for i in ambig_issues)


def test_rust_string_continuations_enum_shifts_and_cfg_test_edge_cases(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.rust_a]
path = "crates/core/src/a.rs"
[components.rust_b]
path = "crates/core/src/b.rs"
[components.rust_c]
path = "crates/core/src/c.rs"
""",
    )

    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        r'''
const FIRST_MSG: &str = "line 1 \
    line 2";

pub const unsafe extern "C" fn launch_continued(
    #[cfg(test)] bogus_param: usize,
    real_widget: usize,
) -> usize {
    let _q = '"';
    let _arr = vec![
        1,
        #[cfg(test)]
        2,
        #[cfg(test)]
        3
    ];
    let _m = match real_widget {
        0 => 1,
        #[cfg(test)]
        1 => 2,
        _ => 3,
    };
    let _h = Holder {
        widget_val: 1,
        #[cfg(test)]
        bogus_field: 2,
    };
    #[cfg(test)]
    let _x = if real_widget < 10 { 1 } else { 2 };
    #[cfg(test)]
    if real_widget < 10 {
        fn bogus_then() {}
    } else {
        fn bogus_else() {}
    }
    real_widget
}

const SECOND_MSG: &str = "line 3 \
    line 4";

unsafe extern "C" {
    fn hidden_extern_call() -> i32;
}

#[repr(u8)]
pub enum BitFlags {
    Alpha = 1 << 0,
    WidgetFlag = 1 << 1,
    TurboFlag = compute_val::<u8, u16>(),
    #[cfg(test)]
    BogusVariant = 1 << 2,
}

pub struct Holder {
    pub widget_val: usize,
    #[cfg(test)]
    pub bogus_field: usize,
}

impl Holder {
    #[getter]
    #[cfg(test)]
    pub fn bogus_getter(&self) -> Result<usize, ()> { Ok(0) }

    pub fn probe_after_cfg_getter(&self) -> Result<usize, ()> { Ok(0) }

    pub fn multiline_self(
        &self,
    ) -> usize {
        self.widget_val
    }
}

#[cfg(test)]
#[allow(dead_code)]
impl<const N: usize> Holder<{ N }> {
    fn bogus_const_generic_impl() {}
}
''',
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "b.rs",
        r"""
pub const FLAG_BITS: usize = 1 << 2;
pub fn launch_continued() {}
pub fn probe_after_cfg_getter() {}
pub fn multiline_self(
    &self,
) -> usize {
    0
}
// Single-component production occurrences so any leak from `a.rs` crosses the 2-component verb threshold.
pub fn bogus_then() {}
pub fn bogus_else() {}
pub fn bogus_getter() {}
pub fn bogus_const_generic_impl() {}
pub fn hidden_extern_call() {}
pub enum OtherFlags {
    First = 1 << 0,
    WidgetFlag = 1 << 1,
    TurboFlag = 1 << 2,
}
pub fn build_buffer(real_widget: usize) -> usize { real_widget }
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "c.rs",
        r"""
// Combined with `b.rs`, `bogus` already exists in 2 components so any leak from `a.rs` hits 3.
pub struct ThirdHolder {
    pub widget_val: usize,
    pub bogus_anchor: usize,
}
pub enum ThirdFlags {
    First = 1 << 0,
    TurboFlag = 1 << 1,
}
pub fn build_buffer() {}
""",
    )

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    leading = {i.message.split("'")[1] for i in issues if i.category == "leading_word"}
    shared = {i.message.split("'")[1] for i in issues if i.category == "shared_word"}

    # `launch` (between backslash-continued strings + `const unsafe extern "C" fn`) and
    # `probe` (after `#[getter] #[cfg(test)]`, confirming `getter` did not leak) ARE flagged.
    # `multiline` (`(&self,)` getter), `hidden` (`unsafe extern "C" { ... }`), and all
    # `#[cfg(test)]` items (including `vec!`, `match`, struct literal, `if/else`, `let`, and
    # `impl<const N> ...<{ N }>`) stay exempt without corrupting subsequent declarations.
    assert leading == {"launch", "probe"}
    # `widget` and `turbo` (variants after `1 << 0` enum discriminants) cross 3 components;
    # `bogus` (`#[cfg(test)]` fields, variants, params, and fns) must never leak from `a.rs`.
    assert {"turbo", "widget"}.issubset(shared)
    assert "bogus" not in shared


def test_rust_std_trait_method_names_exempt_and_params_liveness_only(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\nformatter = "Live via parameter."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.rust_a]
path = "crates/core/src/a.rs"
[components.rust_b]
path = "crates/core/src/b.rs"
[components.rust_c]
path = "crates/core/src/c.rs"
""",
    )
    base_source = """
pub struct Item;
impl Drop for Item {
    fn drop(&mut self) {
        fn rogue_nested() {}
        rogue_nested();
    }
}
impl std::fmt::Display for Item {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>, ephemeral_param: usize) -> std::fmt::Result {
        let _ = (formatter, ephemeral_param);
        Ok(())
    }
}
pub fn build_buffer() {}
"""
    for mod in ("a", "b", "c"):
        _write_file(tmp_path / "crates" / "core" / "src" / f"{mod}.rs", base_source)

    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    shared = {i.message.split("'")[1] for i in issues if i.category == "shared_word"}
    leading = {i.message.split("'")[1] for i in issues if i.category == "leading_word"}
    stale = [i.message for i in issues if i.category == "stale_entry"]
    # `drop` and `fmt` on std-trait impls do not pollute `required_words` or `leading`,
    # parameter names (`ephemeral_param`) are excluded from `shared_word` enforcement while
    # still keeping `formatter` live in terms.toml, and nested `rogue_nested` is still scanned.
    assert "drop" not in shared and "fmt" not in shared
    assert "ephemeral" not in shared and "param" not in shared
    assert not stale
    assert leading == {"rogue"}
    assert {"rogue", "nested"}.issubset(shared)

    # Outside std-trait impls (standalone functions, inherent methods, and non-std traits),
    # `drop` and `fmt` remain enforced in both `leading` and `words`.
    extra_source = (
        base_source
        + """
pub fn drop_buffer() {}
impl Item {
    pub fn fmt_buffer(&self) {}
}
"""
    )
    for mod in ("a", "b", "c"):
        _write_file(tmp_path / "crates" / "core" / "src" / f"{mod}.rs", extra_source)

    issues_after = check_vocabulary(vocab_dir, manifest, tmp_path)
    shared_after = {i.message.split("'")[1] for i in issues_after if i.category == "shared_word"}
    leading_after = {i.message.split("'")[1] for i in issues_after if i.category == "leading_word"}
    assert {"drop", "fmt", "rogue"} == leading_after
    assert {"drop", "fmt", "rogue", "nested"}.issubset(shared_after)


def test_rust_as_and_into_conversion_prefixes_exempt(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms='[core]\nbuffer = "Buffer."\nmut = "Mutable."\npointer = "Raw address."\nslice = "Byte slice."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.rust_a]
path = "crates/core/src/a.rs"
[components.rust_b]
path = "crates/core/src/b.rs"
[components.rust_c]
path = "crates/core/src/c.rs"
""",
    )
    for mod, struct_name in (("a", "Alpha"), ("b", "Beta"), ("c", "Gamma")):
        _write_file(
            tmp_path / "crates" / "core" / "src" / f"{mod}.rs",
            f"""
pub struct {struct_name};
impl {struct_name} {{
    pub fn as_pointer(&self) -> *const u8 {{ std::ptr::null() }}
    pub fn as_mut_pointer(&mut self) -> *mut u8 {{ std::ptr::null_mut() }}
    pub fn as_slice(&mut self) -> &[u8] {{ &[] }}
    pub fn into_buffer(self) -> usize {{ 0 }}
    pub fn build_buffer(&self) {{}}
}}
""",
        )
    assert check_vocabulary(vocab_dir, manifest, tmp_path) == []


def test_pyi_getters_and_standard_noun_methods_symmetric_with_rust(tmp_path: Path) -> None:
    vocab_dir = tmp_path / "vocabulary"
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nclose = "Close resource."\n',
        terms='[core]\nbuffer = "Buffer."\nid = "Identifier."\nlive = "Live."\n',
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.ffi]
path = "src/pkg/_core.pyi"
[components.py_a]
path = "src/pkg/a.py"
[components.rust_a]
path = "crates/core/src/a.rs"
""",
    )
    _write_file(
        tmp_path / "src" / "pkg" / "_core.pyi",
        """
class Index:
    def keys(self) -> list[str]: ...
    def items(self) -> list[tuple[str, int]]: ...
    def numel(self) -> int: ...
    def live_ids(self) -> list[int]: ...
    def custom_metric(self) -> int: ...
    def poke_buffer(self) -> None: ...
    def probe_buffer(self, count: int) -> int: ...
    def close(self) -> None: ...
""",
    )
    _write_file(
        tmp_path / "src" / "pkg" / "a.py",
        """
class Wrapper:
    def keys(self) -> list[str]:
        return []
    def items(self) -> list[tuple[str, int]]:
        return []
    def numel(self) -> int:
        return 0
    def live_ids(self) -> list[int]:
        return []
    def poke_buffer(self) -> None:
        pass
    def probe_buffer(self, count: int) -> int:
        return count
    def close(self) -> None:
        pass
""",
    )
    _write_file(
        tmp_path / "crates" / "core" / "src" / "a.rs",
        """
pub struct Core;
impl Core {
    pub fn custom_metric(&self) -> usize { 0 }
    pub fn live_ids(&self) -> Vec<usize> { Vec::new() }
    pub fn close(&self) {}
}
""",
    )
    issues = check_vocabulary(vocab_dir, manifest, tmp_path)
    leading = {i.message.split("'")[1] for i in issues if i.category == "leading_word"}
    # `.pyi` zero-arg non-None getters (`keys`, `items`, `numel`, `live_ids`, `custom_metric`)
    # and Python standard noun methods (`keys`, `items`, `numel`, `live_ids`) stay exempt,
    # while `.pyi` `-> None` side-effecting methods (`poke_buffer`) and parameterized methods
    # (`probe_buffer`) remain strictly enforced.
    assert leading == {"poke", "probe"}


def test_requirement_scope_excludes_private_params_attrs_and_stopwords_while_preserving_liveness(
    tmp_path: Path,
) -> None:
    vocab_dir = tmp_path / "vocabulary"
    # Stop-words omitted from terms.toml (Wave 2 ready), while `legacy` & `gizmo` exist ONLY
    # in private helpers / parameters / self-attributes (Wave 1 liveness compatibility).
    _write_minimal_dictionaries(
        vocab_dir,
        verbs='[core]\nbuild = "Assemble."\n',
        terms=(
            '[core]\nbuffer = "Buffer."\n'
            'gizmo = "Used only in private helper."\n'
            'legacy = "Used only in self attr."\n'
        ),
    )
    manifest = _write_minimal_manifest(
        tmp_path,
        """
[components.py_a]
path = "src/pkg/a.py"
[components.py_b]
path = "src/pkg/b.py"
[components.py_c]
path = "src/pkg/c.py"
""",
    )
    for mod, cls_name in (("a", "Alpha"), ("b", "Beta"), ("c", "Gamma")):
        _write_file(
            tmp_path / "src" / "pkg" / f"{mod}.py",
            f"""
_PRIVATE_CONST = 1

class _PrivateHelper:
    def fetch_widget(self) -> None:
        pass

class {cls_name}:
    def __init__(self, ephemeral_param: int) -> None:
        self.legacy_state = ephemeral_param
        self.ephemeral_attr = 0

    def _private_verb_gizmo(self) -> None:
        local_ephemeral: int = 1
        _ = local_ephemeral

    def build_buffer_for_all_if_in_new_next_by_on_up(self) -> None:
        pass
""",
        )
    # Zero leading/shared violations for private helpers, params, self-attrs, or English stop-words,
    # and zero stale entries because liveness still scans private helpers and self-attrs.
    assert check_vocabulary(vocab_dir, manifest, tmp_path) == []

