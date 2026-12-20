"""Install the locked environment with CPU-only PyTorch for CI runners.

Validates ``uv.lock`` via ``uv sync --locked --no-install-project`` (with
``--dev`` by default, or ``--no-dev`` with ``--runtime-only``) while skipping
CUDA ``torch``, ``cuda-*``, and ``nvidia-*`` wheels, then installs the exact
locked ``torch`` version from PyTorch's CPU wheel index. Keeps every other
dependency (including ``piper-kernels``, ``triton`` / ``triton-windows``, and
dev tools) at its locked version without triggering a debug Rust build before
``maturin develop --release``.
"""

import argparse
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
_CUDA_PREFIXES = ("cuda-", "nvidia-")
_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PEP440_VERSION_RE = re.compile(
    r"^((?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?)"
    r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?$",
    re.IGNORECASE,
)


def read_lock_plan(lock_path: Path) -> tuple[str, list[str]]:
    """Return ``(torch_base_version, skipped_cuda_packages)`` from ``uv.lock``."""
    document = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = document.get("package")
    if not isinstance(packages, list):
        raise ValueError(f"{lock_path} does not contain a [[package]] list")

    torch_versions: set[str] = set()
    skipped: set[str] = set()
    for entry in packages:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid [[package]] table in {lock_path}")
        name = entry.get("name")
        version = entry.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError(f"Package entry missing string name/version in {lock_path}: {entry!r}")
        canonical = name.lower()
        if canonical == "torch":
            version_match = _PEP440_VERSION_RE.fullmatch(version)
            if version_match is None:
                raise ValueError(f"Invalid PEP 440 torch version in {lock_path}: {version!r}")
            torch_versions.add(version_match.group(1))
            skipped.add(canonical)
        elif canonical.startswith(_CUDA_PREFIXES):
            if not _PACKAGE_NAME_RE.fullmatch(name):
                raise ValueError(f"Invalid package name in {lock_path}: {name!r}")
            skipped.add(name)

    if not torch_versions:
        raise ValueError(f"{lock_path} must lock torch")
    if len(torch_versions) > 1:
        raise ValueError(f"{lock_path} locks conflicting torch versions: {sorted(torch_versions)}")
    return next(iter(torch_versions)), sorted(skipped)


def resolve_venv_python(project_root: Path) -> Path:
    """Resolve the target virtual environment's absolute Python executable path."""
    env_venv = os.environ.get("UV_PROJECT_ENVIRONMENT")
    venv_dir = Path(env_venv) if env_venv else project_root / ".venv"
    if not venv_dir.is_absolute():
        venv_dir = project_root / venv_dir
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run(command: list[str], *, cwd: Path) -> None:
    subprocess.run(command, check=True, cwd=cwd)  # noqa: S603 - fixed uv/venv commands from uv.lock


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for syncing the locked CPU CI environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-only",
        action="store_true",
        help="install only locked runtime dependencies (skip dev dependency group)",
    )
    args = parser.parse_args(argv)

    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv executable not found on PATH")

    project_root = Path(__file__).resolve().parents[1]
    torch_version, skipped = read_lock_plan(project_root / "uv.lock")

    dev_flag = "--no-dev" if args.runtime_only else "--dev"
    sync_cmd = [uv, "sync", "--locked", dev_flag, "--no-install-project"]
    for package in skipped:
        sync_cmd.extend(["--no-install-package", package])
    _run(sync_cmd, cwd=project_root)

    venv_python = resolve_venv_python(project_root)
    _run(
        [
            uv,
            "pip",
            "install",
            "--no-config",
            "--python",
            str(venv_python),
            "--no-deps",
            "--only-binary",
            ":all:",
            "--default-index",
            _CPU_INDEX_URL,
            f"torch=={torch_version}+cpu",
        ],
        cwd=project_root,
    )
    _run(
        [
            str(venv_python),
            "-c",
            "import torch; assert torch.version.cuda is None",
        ],
        cwd=project_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
