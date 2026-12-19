# piper-loader

Piper Loader caches PyTorch model weights and adapters in a 3-tier host/NVMe
store, moves weights onto NVIDIA (CUDA) and AMD (ROCm/HIP) GPUs via a Rust core
with a thin Python facade, and manages multi-GPU collective mailboxes for Piper
Engine.

See [README.md](README.md) for the package overview and
[Development](docs/development.md) for commands, subsystem layout, review
criteria, and commit/release conventions. Docstrings own internal symbol
contracts; keep guides concise and single-owner.

## Containment tiers

Match rigor to blast radius across three layers:

- **Tier 1 — Trust, `unsafe` FFI & Memory/DMA Lifetimes**
  (`crates/piper-loader-core/src/{safetensors,direct_io,gpu_ffi,host_memory,ticket_ring}.rs`,
  `crates/piper-loader-core/src/weight_store/`, `src/lib.rs`, `Cargo.toml`,
  `pyproject.toml`): enforce single-boundary
  validation on untrusted checkpoints (header size, JSON depth, path/symlink
  containment, `FileFingerprint` mutation checks), document exact safety
  invariants on every `unsafe` block, release/unpin/free host memory only after
  in-flight DMA or GPU access finishes, clean up deterministically on partial
  failure, and cover failure paths with negative + red-first tests.
- **Tier 2 — Thin Python Facades & GPU Caches**
  (`src/piper_loader/*.py`): keep interfaces narrow, explicit, and single-owner.
  Validate once at the boundary; defer quantized math, GPU slot-cache directory
  kernels, kernel capability probes, and tensor validation to `piper-kernels`
  and PyTorch rather than mirroring GPU-arch tables or eligibility logic here.
  Keep Python modules free of `weakref`, `contextvars`, `atexit`,
  `threading.local`, `lru_cache`/`cache`/`cached_property`, `__del__`,
  `__setattr__`/`setattr`/`delattr`, `__slots__`/`slots=True`, module-level
  mutable globals, and broad `except Exception:` handlers (use Rust RAII guards
  in `src/lib.rs` for unclosed teardown safety; enforced by
  `tests/test_architecture.py`).
- **Tier 3 — Tests** (`tests/`): assert observable contracts using
  `FakeGpuRuntime` for deterministic CPU CI and real GPU tests for live
  CUDA/ROCm hardware; avoid whitebox coupling to private attributes.

## Stop and ask before inventing machinery

Pause and discuss tradeoffs with the user before:

- re-introducing explicit non-goals (hidden `nn.Module` forward hooks, GGUF,
  Apple MPS, model-level cache orchestration, or mid-forward VRAM resizing),
- widening `WeightStore`, `ModelLoader`, `StateCache`, or
  `CollectiveGroup` to accommodate one architecture's quirk,
- adding dual runtime implementations or duplicating validation already owned by
  `piper-kernels` or PyTorch,
- reaching into private `piper_kernels` or PyTorch internals, or
- folding an opportunistic cross-repo refactor into a focused task.

## Scope and simplifications

- Keep each change focused on one concern. Pre-1.0: do not add legacy shims,
  compatibility wrappers, or migration paths for old callers.
- Actively look for deletions and simplifications during final diff review. When
  a cleaner design goes beyond the current task, present options in tiers
  (**small local cleanup** vs. **deeper/breaking contract simplification**) with
  their payoffs for the user to decide.

## Non-obvious invariants

- **Single wheel per OS, zero GPU SDK at build time:** Dynamically load
  `cudart` / `amdhip64` at runtime on Linux and Windows; never link CUDA/ROCm
  toolkits at compile time. Preserve Rust MSRV `1.88` (`edition = "2024"`).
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
  `set_vram_bytes()` / `rebalance()` / `reset_scores()`, `StateCache.unload()` /
  `StateCache.load()`, `WeightStore.set_budgets()`, and `CollectiveGroup.reset()`
  are step-boundary operations that synchronize in-flight GPU work before
  mutating or freeing backing buffers.
- **Inference-mode safety:** Allocate internal mutable GPU control/state buffers
  under `torch.inference_mode(False)` so later `reset()`/`zero_()` calls work
  even when constructed inside `torch.inference_mode()`.

## Bugs, tests, reviews, and validation

- **Bugs:** Reproduce before editing, fix the root cause at its owner (prefer
  subtracting or narrowing over adding guards), and prove the fix with a
  red-first regression test.
- **Reviews:** Run fresh-context review passes only when triggered by risk:
  **Unsafe FFI & Memory Safety** when touching Tier-1 parsers, `unsafe` code,
  raw pointers, or dependencies; **Concurrency, DMA & Lifecycle** when touching
  locks, threads, streams/events, `TicketRing`, P2P/mapped buffers, or
  reset/close lifecycles ([Reviews](docs/development.md#reviews)). Always finish
  with a brief **Simplicity & Deletion** self-check.
- **Validation:** Run Rust checks (`cargo fmt --all -- --check`,
  `cargo test -p piper-loader-core`, `cargo clippy` with `-D warnings`), Python
  checks (`uv run ruff check .`, `uv run pyright`, `uv run pytest tests -q`),
  and live GPU tests when touching GPU/FFI paths. Report exact checks run and
  any unexercised hardware/OS paths (CUDA, ROCm, Windows WDDM).
