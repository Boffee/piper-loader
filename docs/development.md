# Development

Reference for Piper Loader's build/validation commands, subsystem layout,
documentation ownership, reviews, and commit/release conventions.
Start with [AGENTS.md](../AGENTS.md) for containment tiers and safety rules.

## Setup and validation

```bash
# Rust core checks (CPU, uses FakeGpuRuntime)
cargo fmt --all -- --check
cargo test -p piper-loader-core
cargo clippy -p piper-loader-core --all-targets -- -D warnings
uv run cargo clippy --lib -- -D warnings
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-permissive-provenance" cargo +nightly miri test -p piper-loader-core

# Build Python extension and run CPU checks
uv sync --dev
uv run maturin develop --release
uv run ruff check .
uv run pyright
uv run pytest tests -q
# Regenerate tests/public_api_snapshot.txt after intentional public API changes:
# UPDATE_API_SNAPSHOT=1 uv run pytest tests/test_architecture.py

# Optional: run full live GPU suite in a ROCm/CUDA venv (e.g. 2x AMD RX 9070 XT)
VIRTUAL_ENV=.venv-rocm .venv-rocm/bin/maturin develop --release
HIP_VISIBLE_DEVICES=0,1 .venv-rocm/bin/pytest tests -v

# Optional: verify release wheel + sdist metadata locally
uv run maturin build --release --locked --out /tmp/piper-loader-dist
uv run maturin sdist --out /tmp/piper-loader-dist
uvx --from twine==7.0.0 twine check --strict /tmp/piper-loader-dist/*

# Supply-chain dependency audits (run whenever uv.lock or Cargo.lock changes)
uv run --no-project --python 3.14 tools/audit_dependencies.py
cargo audit --deny yanked
```

- **Pre-commit & guardrails:** `uvx pre-commit install` enables local
  `cargo fmt`, Ruff, Pyright, and `tests/test_architecture.py` hooks from
  [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) without rebuilding
  `_core` on commit. `tests/test_architecture.py` enforces the public API
  snapshot, closed-world acyclic module DAG (with stale-edge ratcheting and
  zero deferred/dynamic imports), Python hygiene AST rules, and doc hygiene
  (links, heading anchors, fenced Python blocks, `piper_loader.*` refs, and
  referenced repo paths).
- **Inner loop vs. outer gate:** iterate on targeted `cargo test` / `pytest`
  cases, then run the full Rust + Python suite once before finishing (for
  doc-only changes, run `tests/test_architecture.py` instead of full runtime
  suites).
- **Lockfiles, supply chain & CI:** commit `Cargo.lock` and `uv.lock`, install
  with `--locked`, and respect the 7-day cooldown in
  [`dependabot.yml`](../.github/dependabot.yml) unless patching an active
  advisory. [ci.yml](../.github/workflows/ci.yml) runs OSV + RustSec auditing,
  Rust/Python checks on `ubuntu-latest` and `windows-latest` (using
  `tools/sync_cpu_ci.py` for CPU-only `torch` and `pytest --timeout=300`),
  Miri and sdist `twine check --strict` on `ubuntu-latest`;
  [security.yml](../.github/workflows/security.yml) runs daily OSV + RustSec
  audits and deeper Rust property-based fuzzing (`PROPTEST_CASES=1000`);
  [release.yml](../.github/workflows/release.yml) builds `manylinux_2_28_x86_64`
  and `win_amd64` wheels + `sdist` with `--locked`, smoke-tests with runtime
  deps, runs `twine check --strict`, publishes to PyPI via Trusted Publishing,
  and creates the GitHub Release.

## Architecture

| Subsystem | Tier | Owns | Main source |
|---|---|---|---|
| Checkpoint indexing | 1 | Handle-free `.safetensors` single/sharded parsing, bounds/fingerprint checks, metadata-only slicing/reshaping, and `piper_quantization` v3 folding/export | `crates/piper-loader-core/src/safetensors.rs`, `src/piper_loader/checkpoint.py` |
| Direct I/O & host memory | 1 | `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` I/O pool, async page I/O, multi-table NVMe `RowStore` + row cache, aligned host chunks, and OS/cgroup/WDDM budget probing | `crates/piper-loader-core/src/{direct_io,async_page_io,io_pool,row_cache,row_store,host_memory}.rs` |
| GPU FFI & sync | 1 | Dynamic `cudart`/`amdhip64` loader, `TicketRing`, P2P enablement, RAII `MappedHostBuffer`, and `FakeGpuRuntime` | `crates/piper-loader-core/src/{gpu_ffi,ticket_ring}.rs` |
| Unified 3-tier host store | 1 | Shared pinned/pageable/NVMe `HostStore` (frequency-gated chunk arena, sticky I/O ring, per-device `TicketRing`s, `MailboxStager`, and `HostStateMap`) and internal staging helpers | `crates/piper-loader-core/src/host_store/`, `src/piper_loader/{host_store,_staging}.py` |
| PyO3 extension | 1 | GIL-released Rust↔Python boundary (`_core`) and type stubs | `src/lib.rs`, `src/piper_loader/_core.pyi` |
| Unified model loader | 2 | `ModelLoader` resident weights plus whole-block, GPU-indexed slice, and row-table streaming over `HostStore` and `RowStore` | `src/piper_loader/{model_loader,_blocks,_slices,_tables}.py` |
| Runtime state cache & packing | 2 | Exclusive read/write `StateCache` over GPU VRAM + `HostStore` and shared 64B-aligned record packing | `src/piper_loader/{_packing,state_cache}.py` |
| Quantized & adapters | 2 | `piper-kernels` `QuantizedWeight` transcoding bridge and online multi-LoRA / delta / complete-value merge | `src/piper_loader/{_quantized,adapters,_adapters}.py` |
| Multi-GPU collectives | 2 | `CollectiveGroup` P2P/`host_mapped` allocation, warmup, WDDM flush, and poison/reset lifecycle | `src/piper_loader/collectives.py` |
| Tests | 3 | Deterministic CPU (`FakeGpuRuntime`) and live CUDA/ROCm GPU contract suites | `tests/test_*.py` |

## Naming vocabulary

Keep names aligned to one meaning per word (named for what they *are*, not what downstream engines or kernels use them for):

- **Top-level storage primitives:** `HostStore` (unified pinned/pageable RAM + NVMe store for discardable weights and non-discardable runtime state) → `ModelLoader` (read-only GPU weights via `offload_blocks`, `offload_slices`, `offload_tables`) and `StateCache` (read/write exclusive GPU ↔ `HostStore` runtime state entries).
- **Memory terms:** `entry` (logical indexed item `0..N-1`), `slot` (physical GPU VRAM cache parking spot mapped via `slot_map`), `buffer` (temporary transfer/staging memory, e.g. `num_io_buffers`, `num_block_buffers`, `StateBuffer`), `chunk` (large raw host RAM allocation block, e.g. `chunk_bytes`, `ChunkArena`).
- **Location terms:** `pinned` always means CPU page-locked RAM; `resident` always means GPU VRAM (`num_resident_blocks`, `num_resident_tables`, `resident_slices`).
- **Type conventions:** `num_*` for object counts (`int`), `max_*` for upper bounds/budgets (`int`), `*_bytes` for byte sizes (`int`), bare plural inputs for item/ID collections, and leading `_` on internal Python modules (`_*.py`) and module-private helpers (package-internal exports from `_*.py` modules stay unprefixed).

## Documentation ownership

Edit in place with one owner per explanation; keep implementation plans and
review logs out of repo docs.

| Document | Owns |
|---|---|
| [README.md](../README.md) | Caller-facing overview, capabilities, quick dev commands |
| [AGENTS.md](../AGENTS.md) | Containment tiers, design rules, non-obvious invariants, workflow/validation policy |
| `docs/development.md` | Setup/validation commands, subsystem table, naming rules, test mechanics, review criteria, commit/release rules |
| [CHANGELOG.md](../CHANGELOG.md) | Caller-observable changes under `## [Unreleased]` and tagged releases |
| Rust & Python docstrings | Internal symbol contracts, safety preconditions, lock/lifetime rules |

## Writing tests

- **Observable contracts & cleanup:** assert byte equivalence, error contracts,
  and zero resource leaks (`live_mapped_allocs == 0`,
  `registered_regions == 0`) rather than monkeypatching private plumbing.
- **CPU vs. live GPU split:** cover every Tier-1 safety invariant, error
  rollback, and lifecycle transition on `FakeGpuRuntime` for Linux/Windows CPU
  CI; verify real `cudart`/`amdhip64` symbol loading, async transfers, CUDA/HIP
  Graph capture & multi-replay, quantized transcode/merge, and 2-GPU
  collectives on hardware when available.
- **No `time.sleep` polling:** synchronize worker threads with `threading.Event`,
  barriers, or stream/device syncs.

## Reviews

Non-trivial changes finish with a **Pass 1 → blind Pass 2 (Simplify-after-Green)**
pass (policy in [AGENTS.md](../AGENTS.md#bugs-tests-reviews-and-validation)):

1. **Pass 1 (build to green):** implement the change cleanly and pass all
   relevant checks.
2. **Blind Pass 2 (Simplify-after-Green):** in a fresh context given only the
   task goal, `git diff` (and modified files), and validation commands, **zoom
   out first**—check whether the overall size and machinery fit the Containment
   Tier and can be solved in far less code by deleting speculative abstractions
   or over-hardening trusted Tier-3 code/tests. Then verify every claim against
   code before editing; delete redundant helpers, prose, and defensive
   boilerplate; tighten real gaps in tests, guardrails, and doc/link
   consistency; and re-run validation. Reject out-of-scope churn and surface
   broader ideas in tiers (**small local cleanup** vs. **deeper/breaking
   contract simplification**) with payoffs for the user to choose.

For every review finding (Pass 2, human, or automated PR reviews), apply the
root-cause simplification rule in [AGENTS.md](../AGENTS.md#bugs-tests-reviews-and-validation).

Apply these review lenses during Pass 2:

1. **Architecture & Simplicity (always):** verify
   [Design & simplicity](../AGENTS.md#design--simplicity) compliance and zero
   dead code, unnecessary indirection, or weakened guardrails/tests.
2. **Security & `unsafe` FFI / Memory Safety (Tier-1 / `unsafe` / dependency changes only):**
   untrusted header/path/symlink bounds, integer overflows on offsets/strides,
   `unsafe` pointer validity and alignment, symbol ABI parity across CUDA and
   HIP on Linux and Windows, MSRV `1.88` compliance, and zero resource leaks on
   error paths.
3. **Concurrency, DMA & Lifecycles (locks, threads, streams/events, `TicketRing`, P2P/mapped buffers, or reset/close changes only):**
   data races, device-context save/restore across threads, cross-stream
   visibility after init/reset, in-flight DMA/kernel access vs. buffer free or
   eviction, CUDA/HIP Graph capture hazards (no host sync or `stream_query`
   during capture), and poison/timeout recovery invariants.

## Commits, pull requests, and releases

- **Commits:** imperative subject `<= 72` chars with **no type prefix** (`feat:`,
  `fix:`, `chore:` belong in `CHANGELOG.md`); blank line + body wrapped at 72
  chars explaining *why*.
- **Pull requests:** state **Problem**, **Change**, **Safety / Lifetimes** (for
  Tier-1/concurrency changes), and **Validation** (exact commands, pass counts,
  and unexercised GPU/OS paths).
- **Releases:** bump `pyproject.toml` (PEP 440, e.g. `0.1.0rc2`), `Cargo.toml`
  (SemVer, e.g. `0.1.0-rc.2`), and `CHANGELOG.md` (`## [0.1.0rc2]`), refresh
  `Cargo.lock` + `uv.lock`, push `main`, then push annotated tag `v<version>`.
