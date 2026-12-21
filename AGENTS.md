# piper-loader

Piper Loader caches PyTorch model weights and adapters in a 3-tier host/NVMe
store, moves weights onto NVIDIA (CUDA) and AMD (ROCm/HIP) GPUs via a Rust core
with a thin Python facade, and manages multi-GPU collective mailboxes for Piper
Engine.

See [README.md](README.md) for the package overview,
[ARCHITECTURE.md](ARCHITECTURE.md) (generated from
[architecture.toml](architecture.toml)) for the enforced Rust + Python
dependency DAG and subsystem map, and [Development](docs/development.md) for
commands, review criteria, and commit/release conventions. Docstrings own
internal symbol contracts; keep guides concise and single-owner.

## Containment tiers

Match rigor to blast radius across three layers:

- **Tier 1 — Trust, `unsafe` FFI & Memory/DMA Lifetimes**
  (`crates/piper-loader-core/src/`, `src/*.rs`,
  `src/piper_loader/{_core.pyi,_safetensors.py,_staging.py,checkpoint.py,host_store.py}`,
  `Cargo.toml`, `pyproject.toml`, `architecture.toml`, `tools/`): enforce single-boundary validation on untrusted
  checkpoints (header size, JSON depth, path/symlink containment,
  `FileFingerprint` mutation checks), document exact safety invariants on every
  `unsafe` block and raw-pointer FFI/`ctypes` handoff, release/unpin/free host
  memory only after in-flight DMA or GPU access finishes, clean up
  deterministically on partial failure, and cover failure paths with negative +
  red-first tests.
- **Tier 2 — Thin Python Facades & GPU Caches** (remaining
  `src/piper_loader/*.py`): keep interfaces narrow, explicit, and single-owner.
  Validate once at the boundary; defer quantized math, GPU slot-cache directory
  kernels, kernel capability probes, and tensor validation to `piper-kernels`
  and PyTorch rather than mirroring GPU-arch tables or eligibility logic here.
  All modules under `src/piper_loader/` must stay free of typing escapes,
  dynamic/lazy attribute or global hooks, dataclass `slots`, deferred/dynamic
  imports, module-level mutable state, and broad `except Exception:` handlers
  (use Rust RAII guards in `src/guards.rs` for unclosed teardown safety; exact
  rules enforced by `tests/test_architecture.py`).
- **Tier 3 — Tests** (`tests/`): assert observable contracts using
  `FakeGpuRuntime` for deterministic CPU CI and real GPU tests for live
  CUDA/ROCm hardware; avoid shadow fake re-implementations of production state
  machines and whitebox coupling to private attributes.

## Design & simplicity

- **Simplest general mechanism & 1-way DAG:** Before adding a new subsystem or
  cross-module state, sketch the 1-way dependency DAG in `architecture.toml`
  and start from the simplest general data structure that fits the real
  constraints.
- **Concrete ownership & single-source config:** Keep owned components concrete
  and direct—avoid generic middleman containers, pass-through proxy wrappers,
  or upward callbacks. Expose one canonical knob and unit per resource/concept
  at init/load time instead of threading per-call flags.
- **Stop and ask before inventing machinery:** Pause and discuss tradeoffs with
  the user before:
  - re-introducing explicit non-goals (hidden `nn.Module` forward hooks, GGUF,
    Apple MPS, model-level cache orchestration, or mid-forward VRAM resizing),
  - widening `HostStore`, `ModelLoader`, `StateCache`, or `CollectiveGroup` to
    accommodate one architecture's quirk,
  - adding dual runtime implementations or duplicating validation already owned
    by `piper-kernels` or PyTorch,
  - reaching into private `piper_kernels` or PyTorch internals, or
  - folding an opportunistic cross-repo refactor into a focused task.
- **Keep scope tight:** Keep each change focused on one concern. Pre-1.0: do
  not add legacy shims, compatibility wrappers, or migration paths for old
  callers.

## Non-obvious invariants

- **Single wheel per OS, zero GPU SDK at build time:** Dynamically load
  `cudart` / `amdhip64` at runtime on Linux and Windows; never link CUDA/ROCm
  toolkits at compile time. Preserve Rust MSRV `1.95` (`edition = "2024"`,
  enforced from `Cargo.toml` in CI).
- **DMA & buffer lifetimes:** Never overwrite a GPU streaming buffer or slot
  until its `last_reader_ticket` has completed on the copy stream. Never evict,
  unpin, or free a pinned/pageable host chunk or `MappedHostBuffer` while any
  GPU kernel or async H2D DMA referencing it may still be in flight.
- **CUDA/HIP Graph safety:** `stream_slices()`, `StateCache.put()` / `fetch()`,
  and `ModelLoader` `stream_blocks()` / `use_block()` capture paths must perform
  zero host syncs during capture/replay. Never call `stream_query` or drop
  `MappedHostBuffer` handles while a stream is capturing
  (`hipHostFree`/`cudaFreeHost` invalidates capture).
- **Step-boundary mutations:** `ModelLoader.unload()` / `load()` /
  `set_vram_bytes()`, `StateCache.unload()` / `load()`,
  `HostStore.set_budgets()`, and `CollectiveGroup.reset()` are step-boundary
  operations that synchronize in-flight GPU work before mutating or freeing
  backing buffers.
- **Inference-mode safety:** Allocate internal mutable GPU control/state buffers
  under `torch.inference_mode(False)` so later `reset()`/`zero_()` calls work
  even when constructed inside `torch.inference_mode()`.

## Bugs, tests, reviews, and validation

- **Bugs & review findings:** Reproduce/verify before editing and fix the root
  cause at its owner by simplifying, generalizing, or deleting the faulty
  mechanism—not bolting on guards or special cases (additive patches are the
  rare exception when simplification genuinely cannot resolve the issue). Prove
  bug fixes with a red-first regression test; limit red-first checks to bug
  fixes and Tier-1 safety/lifecycle tests.
- **Reviews (Pass 1 → blind Pass 2):** Once Pass 1 is green on any non-trivial
  change (features, refactors, multi-file edits, docs, or guardrails), run a
  **blind fresh-context Pass 2 (Simplify-after-Green)** subagent given only the
  task goal, `git diff`, and validation commands—never Pass 1's conversation or
  rationale—applying the lenses in [Reviews](docs/development.md#reviews). Skip
  Pass 2 only for tiny local edits (do one brief diff self-check).
- **Validation:** Run the Rust and Python checks in
  [Setup and validation](docs/development.md#setup-and-validation) (plus live
  GPU tests when touching GPU/FFI paths, and lockfile audits whenever
  `uv.lock` or `Cargo.lock` changes; `tests/test_architecture.py` suffices
  for doc-only changes). Report exact checks run and any unexercised
  hardware/OS paths (CUDA, ROCm, Windows WDDM).
