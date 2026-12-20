"""Offline unit tests for ``tools/audit_dependencies.py`` and ``tools/sync_cpu_ci.py``."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tools import audit_dependencies, sync_cpu_ci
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
