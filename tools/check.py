"""Canonical verification runner shared by local dev, agents, and CI.

Runs named validation suites with fast-fail ordering so CI and local checks
cannot drift:

- ``rust``: ``cargo fmt --check``, core ``cargo clippy``, core ``cargo test``
- ``python``: architecture check, vocabulary check, ``ruff``, ``pyright``, PyO3
  ``cargo clippy``, ``maturin develop --release --locked``, and full ``pytest``
- ``docs``: architecture check, vocabulary check, and ``tests/test_architecture.py``
- ``miri``: core crate under Miri (uses ``cargo-nextest`` when installed)
- ``audit``: ``uv.lock`` (OSV) + ``Cargo.lock`` (RustSec) dependency audits
- ``all`` (default): ``rust`` followed by ``python``
"""

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIRIFLAGS = "-Zmiri-disable-isolation -Zmiri-permissive-provenance"
SUITE_CHOICES = ("all", "rust", "python", "docs", "miri", "audit")
_CARGO_SUITES = frozenset({"rust", "python", "miri", "audit"})
_UV_SUITES = frozenset({"python", "docs"})


@dataclass(frozen=True)
class CheckStep:
    """One executable check command and optional environment overrides."""

    name: str
    cmd: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()


def _require_exe(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise RuntimeError(f"{name} executable not found on PATH")
    return resolved


def resolve_miri_prefix(cargo: str) -> tuple[str, ...]:
    """Return the cargo command prefix that provides ``cargo miri``."""
    for prefix in ((cargo,), (cargo, "+nightly")):
        probe = subprocess.run(  # noqa: S603 - fixed cargo miri probe
            [*prefix, "miri", "--version"],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return (*prefix, "miri")
    raise RuntimeError("Miri toolchain not found; install nightly with the miri component")


def _expand_suites(suites: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for suite in suites or ("all",):
        if suite not in SUITE_CHOICES:
            raise ValueError(f"Unknown check suite: {suite!r}")
        targets = ("rust", "python") if suite == "all" else (suite,)
        for target in targets:
            if target not in expanded:
                expanded.append(target)
    return expanded


def _rust_steps(cargo: str) -> list[CheckStep]:
    return [
        CheckStep("cargo fmt", (cargo, "fmt", "--all", "--", "--check")),
        CheckStep(
            "cargo clippy (core)",
            (cargo, "clippy", "--locked", "-p", "piper-loader-core", "--all-targets", "--", "-D", "warnings"),
        ),
        CheckStep("cargo test (core)", (cargo, "test", "--locked", "-p", "piper-loader-core")),
    ]


def _python_steps(uv: str, cargo: str) -> list[CheckStep]:
    return [
        CheckStep(
            "architecture check",
            (uv, "run", "--no-sync", "python", "tools/check_architecture.py", "--check-doc"),
        ),
        CheckStep(
            "vocabulary check",
            (uv, "run", "--no-sync", "python", "tools/check_vocabulary.py"),
        ),
        CheckStep("ruff check", (uv, "run", "--no-sync", "ruff", "check", ".")),
        CheckStep("pyright", (uv, "run", "--no-sync", "pyright")),
        CheckStep(
            "cargo clippy (pyo3)",
            (uv, "run", "--no-sync", cargo, "clippy", "--locked", "--lib", "--", "-D", "warnings"),
        ),
        CheckStep("maturin develop", (uv, "run", "--no-sync", "maturin", "develop", "--release", "--locked")),
        CheckStep("pytest", (uv, "run", "--no-sync", "pytest", "tests", "-q", "--timeout=300")),
    ]


def _docs_steps(uv: str) -> list[CheckStep]:
    return [
        CheckStep(
            "architecture check",
            (uv, "run", "--no-sync", "python", "tools/check_architecture.py", "--check-doc"),
        ),
        CheckStep(
            "vocabulary check",
            (uv, "run", "--no-sync", "python", "tools/check_vocabulary.py"),
        ),
        CheckStep("architecture tests", (uv, "run", "--no-sync", "pytest", "tests/test_architecture.py", "-q")),
    ]


def _miri_steps(cargo: str) -> list[CheckStep]:
    miri = resolve_miri_prefix(cargo)
    miriflags = os.environ.get("MIRIFLAGS") or DEFAULT_MIRIFLAGS
    env = (("MIRIFLAGS", miriflags),)
    if shutil.which("cargo-nextest") is not None:
        return [
            CheckStep("miri nextest (core)", (*miri, "nextest", "run", "--locked", "-p", "piper-loader-core"), env),
            CheckStep("miri doctest (core)", (*miri, "test", "--locked", "-p", "piper-loader-core", "--doc"), env),
        ]
    return [CheckStep("miri test (core)", (*miri, "test", "--locked", "-p", "piper-loader-core"), env)]


def _audit_steps(cargo: str) -> list[CheckStep]:
    return [
        CheckStep("osv audit (uv.lock)", (sys.executable, str(REPO_ROOT / "tools" / "audit_dependencies.py"))),
        CheckStep("cargo audit (Cargo.lock)", (cargo, "audit", "--deny", "yanked")),
    ]


def build_plan(suites: Sequence[str]) -> list[CheckStep]:
    """Expand requested suite names into deduplicated ordered check steps."""
    expanded = _expand_suites(suites)
    cargo = _require_exe("cargo") if any(s in _CARGO_SUITES for s in expanded) else ""
    uv = _require_exe("uv") if any(s in _UV_SUITES for s in expanded) else ""

    builders: dict[str, Callable[[], list[CheckStep]]] = {
        "rust": lambda: _rust_steps(cargo),
        "python": lambda: _python_steps(uv, cargo),
        "docs": lambda: _docs_steps(uv),
        "miri": lambda: _miri_steps(cargo),
        "audit": lambda: _audit_steps(cargo),
    }
    steps: list[CheckStep] = []
    seen_names: set[str] = set()
    for suite in expanded:
        for step in builders[suite]():
            if step.name not in seen_names:
                seen_names.add(step.name)
                steps.append(step)
    return steps


def run_plan(steps: Sequence[CheckStep], *, cwd: Path = REPO_ROOT) -> int:
    """Execute ``steps`` sequentially, failing fast on the first non-zero exit."""
    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    for step in steps:
        env = dict(os.environ)
        env.update(step.env)
        rendered = shlex.join(step.cmd)
        if gha:
            sys.stdout.write(f"::group::{step.name}\n$ {rendered}\n")
        else:
            sys.stdout.write(f"==> {step.name}: {rendered}\n")
        sys.stdout.flush()

        try:
            completed = subprocess.run(step.cmd, cwd=cwd, env=env, check=False)  # noqa: S603 - fixed verification steps
        finally:
            if gha:
                sys.stdout.write("::endgroup::\n")
                sys.stdout.flush()
        if completed.returncode != 0:
            sys.stderr.write(f"FAILED: {step.name} (exit {completed.returncode})\n")
            return completed.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running repository verification suites."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "suites",
        nargs="*",
        choices=SUITE_CHOICES,
        default=["all"],
        help="Suites to run (default: all = rust + python).",
    )
    args = parser.parse_args(argv)
    return run_plan(build_plan(args.suites))


if __name__ == "__main__":
    raise SystemExit(main())
