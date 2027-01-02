"""Offline unit tests for ``tools/{_scan,audit_dependencies,check,sync_cpu_ci}.py``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest

from tools import _scan, audit_dependencies, check, sync_cpu_ci
from tools.audit_dependencies import (
    IGNORED_VULNS,
    PIP_AUDIT_EXCLUDE_NEWER,
    PIP_AUDIT_VERSION,
    audit_lockfile,
    load_locked_requirements,
)
from tools.sync_cpu_ci import read_lock_plan, resolve_venv_python


def test_load_locked_requirements_deduplicates_local_versions_and_skips_editable(
    tmp_path: Path,
) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        """
version = 1

[[package]]
name = "piper-loader"
version = "0.2.0rc10"
source = { editable = "." }

[[package]]
name = "Torch"
version = "2.15.0+cu132"
source = { registry = "https://download.pytorch.org/whl/cu132" }

[[package]]
name = "torch"
version = "2.15.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "Foo_Bar"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "foo.bar"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "foo-bar"
version = "2.0.0"
source = { registry = "https://pypi.org/simple" }
""",
        encoding="utf-8",
    )

    layers = load_locked_requirements(lockfile)
    assert layers == [
        ["foo-bar==1.0.0", "torch==2.15.0"],
        ["foo-bar==2.0.0"],
    ]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("version = 1\npackage = []\n", "No auditable packages"),
        ("version = 1\npackage = {}\n", "Expected \\[\\[package\\]\\]"),
        ('version = 1\n[[package]]\nname = "bad"\nversion = "1.0.0\\n-r /etc/passwd"\n', "Invalid PEP 440"),
        ('version = 1\n[[package]]\nname = "bad"\nversion = "1.0.0+\\n-r /etc/passwd"\n', "Invalid PEP 440"),
        ('version = 1\n[[package]]\nname = "bad"\nversion = "1.0.0+"\n', "Invalid PEP 440"),
        ('version = 1\n[[package]]\nname = "requests==999.0.0 #"\nversion = "2.0.0"\n', "Invalid package name"),
        ('version = 1\n[[package]]\nname = "bar"\nversion = "+cu132"\n', "Invalid PEP 440"),
    ],
    ids=[
        "empty-packages",
        "non-list-packages",
        "newline-directive-in-version",
        "newline-directive-in-local-suffix",
        "empty-local-suffix",
        "comment-injection-in-name",
        "local-only-version",
    ],
)
def test_load_locked_requirements_rejects_malformed_or_empty_lockfiles(
    tmp_path: Path,
    content: str,
    match: str,
) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        load_locked_requirements(lockfile)


def test_load_locked_requirements_reads_repo_lockfile() -> None:
    repo_lockfile = Path(__file__).resolve().parents[1] / "uv.lock"
    layers = load_locked_requirements(repo_lockfile)
    all_reqs = {req for layer in layers for req in layer}

    assert all(not req.startswith("piper-loader==") for req in all_reqs)
    assert all("+" not in req for req in all_reqs)
    assert any(req.startswith("torch==") for req in all_reqs)
    assert any(req.startswith("piper-kernels==") for req in all_reqs)
    assert any(req.startswith("pytest-timeout==") for req in all_reqs)
    assert IGNORED_VULNS == ()


def test_audit_lockfile_requires_uvx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text('version = 1\n[[package]]\nname = "pkg"\nversion = "1.0.0"\n', "utf-8")
    monkeypatch.setattr(audit_dependencies.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="uvx executable not found"):
        audit_lockfile(lockfile)


def test_audit_lockfile_passes_expected_cli_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        'version = 1\n[[package]]\nname = "torch"\nversion = "2.15.0+cu132"\n',
        encoding="utf-8",
    )
    recorded_cmds: list[list[str]] = []
    recorded_reqs: list[str] = []

    def fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        recorded_cmds.append(list(cmd))
        req_index = cmd.index("-r") + 1
        recorded_reqs.append(Path(cmd[req_index]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(audit_dependencies.shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(audit_dependencies.subprocess, "run", fake_run)

    assert audit_lockfile(lockfile) == 0
    assert recorded_reqs == ["torch==2.15.0\n"]
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[:8] == [
        "/usr/bin/uvx",
        "--no-config",
        "--isolated",
        "--exclude-newer",
        PIP_AUDIT_EXCLUDE_NEWER,
        "--from",
        f"pip-audit=={PIP_AUDIT_VERSION}",
        "pip-audit",
    ]
    for flag in ("--no-deps", "--disable-pip", "--strict", "-s", "osv"):
        assert flag in cmd
    assert "--ignore-vuln" not in cmd

    monkeypatch.setattr(audit_dependencies, "IGNORED_VULNS", (("CVE-0000-0001", "test only"),))
    recorded_cmds.clear()
    assert audit_lockfile(lockfile) == 0
    idx = recorded_cmds[0].index("--ignore-vuln")
    assert recorded_cmds[0][idx + 1] == "CVE-0000-0001"


def test_audit_lockfile_runs_all_layers_and_returns_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        """
version = 1
[[package]]
name = "multi"
version = "1.0.0"
[[package]]
name = "multi"
version = "2.0.0"
""",
        encoding="utf-8",
    )
    seen_layers: list[str] = []
    return_codes = iter((1, 2))

    def fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        req_index = cmd.index("-r") + 1
        seen_layers.append(Path(cmd[req_index]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, next(return_codes))

    monkeypatch.setattr(audit_dependencies.shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(audit_dependencies.subprocess, "run", fake_run)

    assert audit_dependencies.main(["--lockfile", str(lockfile)]) == 1
    assert seen_layers == ["multi==1.0.0\n", "multi==2.0.0\n"]


def test_read_lock_plan_extracts_torch_and_cuda_packages(tmp_path: Path) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        """
version = 1
[[package]]
name = "torch"
version = "2.15.0+cu132"
[[package]]
name = "torch"
version = "2.15.0"
[[package]]
name = "nvidia-cublas"
version = "13.0.0"
[[package]]
name = "cuda-toolkit"
version = "13.2.0"
[[package]]
name = "piper-kernels"
version = "0.10.0rc11"
""",
        encoding="utf-8",
    )

    torch_version, skipped = read_lock_plan(lockfile)
    assert torch_version == "2.15.0"
    assert skipped == ["cuda-toolkit", "nvidia-cublas", "torch"]

    repo_lockfile = Path(__file__).resolve().parents[1] / "uv.lock"
    repo_torch, repo_skipped = read_lock_plan(repo_lockfile)
    assert repo_torch and "+" not in repo_torch
    assert "torch" in repo_skipped
    assert any(pkg.startswith("nvidia-") for pkg in repo_skipped)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("version = 1\npackage = {}\n", "does not contain a \\[\\[package\\]\\] list"),
        ('version = 1\npackage = ["not-a-table"]\n', "Invalid \\[\\[package\\]\\] table"),
        ('version = 1\n[[package]]\nname = "pytest"\nversion = "9.1.0"\n', "must lock torch"),
        ('version = 1\n[[package]]\nname = "torch"\nversion = "+cu132"\n', "Invalid PEP 440 torch version"),
        ('version = 1\n[[package]]\nname = "torch"\nversion = "2.15.0+\\n--index"\n', "Invalid PEP 440 torch version"),
        (
            'version = 1\n[[package]]\nname = "torch"\nversion = "2.15.0+cu132"\n'
            '[[package]]\nname = "torch"\nversion = "2.15.1"\n',
            "conflicting torch versions",
        ),
        (
            'version = 1\n[[package]]\nname = "torch"\nversion = "2.15.0"\n'
            '[[package]]\nname = "nvidia-bad --flag"\nversion = "1.0.0"\n',
            "Invalid package name",
        ),
    ],
    ids=[
        "non-list-packages",
        "non-table-package",
        "missing-torch",
        "empty-base-torch-version",
        "malformed-torch-local-version",
        "conflicting-torch-versions",
        "malformed-cuda-package-name",
    ],
)
def test_read_lock_plan_rejects_invalid_lockfiles(tmp_path: Path, content: str, match: str) -> None:
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        read_lock_plan(lockfile)


def test_resolve_venv_python_handles_default_empty_relative_and_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_python = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"

    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    assert resolve_venv_python(tmp_path) == tmp_path / ".venv" / rel_python

    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "")
    assert resolve_venv_python(tmp_path) == tmp_path / ".venv" / rel_python

    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", ".venv-cpu")
    assert resolve_venv_python(tmp_path) == tmp_path / ".venv-cpu" / rel_python

    abs_env = tmp_path / "custom-venv"
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(abs_env))
    assert resolve_venv_python(tmp_path) == abs_env / rel_python


def test_sync_cpu_ci_main_requires_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync_cpu_ci.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="uv executable not found"):
        sync_cpu_ci.main([])


@pytest.mark.parametrize(
    ("argv", "expected_dev_flag"),
    [
        ([], "--dev"),
        (["--runtime-only"], "--no-dev"),
    ],
    ids=["dev", "runtime-only"],
)
def test_sync_cpu_ci_main_invokes_expected_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_dev_flag: str,
) -> None:
    commands: list[tuple[list[str], Path]] = []

    def fake_run(cmd: list[str], *, check: bool, cwd: Path) -> subprocess.CompletedProcess[str]:
        assert check is True
        commands.append((list(cmd), cwd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sync_cpu_ci.shutil, "which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr(sync_cpu_ci, "read_lock_plan", lambda _p: ("2.15.0", ["cuda-bindings", "torch"]))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "venv"))
    monkeypatch.setattr(sync_cpu_ci.subprocess, "run", fake_run)

    assert sync_cpu_ci.main(argv) == 0
    assert len(commands) == 3
    assert commands[0][0] == [
        "/usr/bin/uv",
        "sync",
        "--locked",
        expected_dev_flag,
        "--no-install-project",
        "--no-install-package",
        "cuda-bindings",
        "--no-install-package",
        "torch",
    ]
    assert commands[1][0][:4] == ["/usr/bin/uv", "pip", "install", "--no-config"]
    assert "--default-index" in commands[1][0]
    assert commands[1][0][-1] == "torch==2.15.0+cpu"
    expected_py = str(resolve_venv_python(Path(__file__).resolve().parents[1]))
    assert commands[2][0][0] == expected_py
    assert "torch.version.cuda is None" in commands[2][0][-1]


def test_check_build_plan_expands_and_deduplicates_suites(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/usr/bin/{name}")

    all_steps = check.build_plan([])
    assert [s.name for s in all_steps] == [
        "cargo fmt",
        "cargo clippy (core)",
        "cargo test (core)",
        "architecture check",
        "vocabulary check",
        "ruff check",
        "pyright",
        "cargo clippy (pyo3)",
        "maturin develop",
        "pytest",
    ]

    pyo3_clippy = next(s for s in all_steps if s.name == "cargo clippy (pyo3)")
    assert pyo3_clippy.cmd[:4] == ("/usr/bin/uv", "run", "--no-sync", "/usr/bin/cargo")

    # Combining docs + python deduplicates shared architecture and vocabulary checks.
    combined = check.build_plan(["docs", "python"])
    assert [s.name for s in combined].count("architecture check") == 1
    assert [s.name for s in combined].count("vocabulary check") == 1
    assert "architecture tests" in [s.name for s in combined]

    audit_steps = check.build_plan(["audit"])
    assert audit_steps[0].cmd == (sys.executable, str(check.REPO_ROOT / "tools" / "audit_dependencies.py"))
    assert audit_steps[1].cmd == ("/usr/bin/cargo", "audit", "--deny", "yanked")


def test_check_build_plan_rejects_unknown_suite_and_missing_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check.shutil, "which", lambda _name: None)
    with pytest.raises(ValueError, match="Unknown check suite"):
        check.build_plan(["rust", "bogus"])

    with pytest.raises(RuntimeError, match="cargo executable not found"):
        check.build_plan(["rust"])
    with pytest.raises(RuntimeError, match="cargo executable not found"):
        check.build_plan(["python"])
    with pytest.raises(RuntimeError, match="uv executable not found"):
        check.build_plan(["docs"])


def test_check_miri_resolves_toolchain_and_nextest_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIRIFLAGS", raising=False)

    # Default cargo lacks miri; +nightly succeeds; cargo-nextest installed.
    def fake_probe(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        rc = 0 if "+nightly" in cmd else 1
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(check.subprocess, "run", fake_probe)
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/usr/bin/{name}")

    steps = check.build_plan(["miri"])
    assert [s.name for s in steps] == ["miri nextest (core)", "miri doctest (core)"]
    assert steps[0].cmd[:4] == ("/usr/bin/cargo", "+nightly", "miri", "nextest")
    assert steps[1].cmd[-1] == "--doc"
    assert steps[0].env == (("MIRIFLAGS", check.DEFAULT_MIRIFLAGS),)

    # Without cargo-nextest, falls back to cargo miri test and respects MIRIFLAGS override.
    monkeypatch.setenv("MIRIFLAGS", "-Zmiri-custom")
    monkeypatch.setattr(
        check.shutil,
        "which",
        lambda name: "/usr/bin/cargo" if name == "cargo" else None,
    )
    fallback = check.build_plan(["miri"])
    assert [s.name for s in fallback] == ["miri test (core)"]
    assert fallback[0].cmd == ("/usr/bin/cargo", "+nightly", "miri", "test", "--locked", "-p", "piper-loader-core")
    assert fallback[0].env == (("MIRIFLAGS", "-Zmiri-custom"),)

    # Missing miri on both default and +nightly fails explicitly.
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 1),
    )
    with pytest.raises(RuntimeError, match="Miri toolchain not found"):
        check.build_plan(["miri"])


def test_check_run_plan_fails_fast_and_formats_gha_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[tuple[str, ...], str | None]] = []
    codes = iter((0, 7, 0))

    def fake_run(
        cmd: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[str]:
        assert cwd == tmp_path
        assert check is False
        seen.append((cmd, env.get("EXTRA_FLAG")))
        return subprocess.CompletedProcess(cmd, next(codes))

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(check.subprocess, "run", fake_run)

    plan = [
        check.CheckStep("step-a", ("cmd-a",), (("EXTRA_FLAG", "1"),)),
        check.CheckStep("step-b", ("cmd-b",)),
        check.CheckStep("step-c", ("cmd-c",)),
    ]
    assert check.run_plan(plan, cwd=tmp_path) == 7
    assert seen == [(("cmd-a",), "1"), (("cmd-b",), None)]
    captured = capsys.readouterr()
    assert "::group::step-a" in captured.out
    assert "::endgroup::" in captured.out
    assert "FAILED: step-b (exit 7)" in captured.err

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert check.run_plan([check.CheckStep("ok-step", ("cmd-ok",))], cwd=tmp_path) == 0
    local_out = capsys.readouterr().out
    assert "==> ok-step: cmd-ok" in local_out


def test_scan_rust_stripping_and_cfg_test_token_filtering() -> None:
    src = r'''
// crate::comment::ignored
/* outer /* nested crate::comment::nested */
   still comment */
const S: &str = "line 1 \
    crate::string::ignored";
const R: &str = r#"crate::raw::ignored"#;
const B: &[u8] = br#"crate::braw::ignored"#;
const Q: char = '"';
pub fn live<'a, 'static>(x: &'a u8) -> &'a u8 { x }
#[allow(dead_code)]
#[cfg(test)]
const TEST_EXPR: usize = { 1 } + crate::test_only::Y;
#[cfg(test)]
mod tests { use super::secret; }
#[cfg(all(test, not(miri)))]
fn miri_skipped_test_helper() { let _ = hidden_in_all; }
#[cfg(not(test))]
fn kept_non_test_fn() {}
#[cfg(any(test, unix))]
fn kept_any_fn() {}
pub struct WithCfgField {
    #[cfg(test)]
    pub test_map: HashMap<String, Vec<usize>>,
    pub kept_field: u32,
}
fn init_literal(x: i32, y: i32, z: i32, w: i32) {
    let _ = S {
        #[cfg(test)]
        cmp_field: x < y,
        kept_lit: z > w,
    };
}
#[derive(Debug)]
pub struct Kept;
'''
    stripped = _scan.strip_rust_comments_and_strings(src)
    assert "ignored" not in stripped
    assert stripped.count("\n") == src.count("\n")

    tokens = _scan.strip_cfg_test_tokens(_scan.tokenize_rust(src))
    assert "TEST_EXPR" not in tokens
    assert "test_only" not in tokens
    assert "secret" not in tokens
    assert "miri_skipped_test_helper" not in tokens
    assert "hidden_in_all" not in tokens
    assert "test_map" not in tokens
    assert "HashMap" not in tokens
    assert "cmp_field" not in tokens
    assert "kept_non_test_fn" in tokens
    assert "kept_any_fn" in tokens
    assert "kept_field" in tokens
    assert "kept_lit" in tokens
    assert "live" in tokens
    assert "'a" in tokens
    assert "Kept" in tokens
    assert "derive" in tokens


def test_scan_manifest_layout_discovery_and_windows_paths(tmp_path: Path) -> None:
    assert _scan.is_rust_test_path(PureWindowsPath(r"host_store\tests\extra.rs"))
    assert _scan.is_rust_test_path(PureWindowsPath(r"host_store\tests.rs"))
    assert not _scan.is_rust_test_path(PureWindowsPath(r"host_store\test_helpers.rs"))
    assert _scan.rust_module_path(PureWindowsPath("lib.rs")) == ()
    assert _scan.rust_module_path(PureWindowsPath(r"sub\mod.rs")) == ("sub",)
    assert _scan.rust_module_path(PureWindowsPath(r"sub\item.rs")) == ("sub", "item")

    manifest = tmp_path / "architecture.toml"
    manifest.write_text(
        'python_root = "src/pkg"\n'
        'rust_core_root = "crates/core/src"\n'
        'rust_ffi_root = "src"\n'
        '[components.py_a]\npath = "src/pkg/a.py"\n'
        '[components.py_dup]\npaths = ["src/pkg"]\n'
        '[components.ffi]\npath = "src/lib.rs"\n'
        '[components.core]\npath = "crates/core/src/a.rs"\n',
        encoding="utf-8",
    )
    for rel in (
        "src/pkg/a.py",
        "src/lib.rs",
        "crates/core/src/lib.rs",
        "crates/core/src/a.rs",
        "crates/core/src/orphan.rs",
        "crates/core/src/tests.rs",
        "crates/core/src/sub/tests/extra.rs",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    layout = _scan.load_source_layout(manifest)
    py_files, ffi_files, core_files = _scan.discover_source_files(layout, tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in py_files] == ["src/pkg/a.py"]
    assert [p.relative_to(tmp_path).as_posix() for p in ffi_files] == ["src/lib.rs"]
    assert [p.relative_to(tmp_path).as_posix() for p in core_files] == [
        "crates/core/src/a.rs",
        "crates/core/src/orphan.rs",
    ]

    mapped, errors = _scan.map_files_to_components(
        [*py_files, *ffi_files, *core_files], layout.component_paths, tmp_path
    )
    assert {rel for _, rel, _ in mapped} == {"src/lib.rs", "crates/core/src/a.rs"}
    assert any("ambiguous ownership for src/pkg/a.py" in e for e in errors)
    assert any("unregistered source file" in e and "orphan.rs" in e for e in errors)

    bad_manifest = tmp_path / "bad.toml"
    bad_manifest.write_text(
        'python_root = "src/pkg"\nrust_core_root = "c"\nrust_ffi_root = "s"\n'
        '[components.bad]\npath = "a"\npaths = ["b"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one of 'path' or 'paths'"):
        _scan.load_source_layout(bad_manifest)
