# piper-loader

3-tier host/NVMe store, CUDA + ROCm/HIP GPU loader (Rust core + thin Python
facade), and multi-GPU collective mailboxes for **Piper Engine**.

Start with [ARCHITECTURE.md](ARCHITECTURE.md) (generated from
[architecture.toml](architecture.toml)) for the closed-world component map,
containment tiers, and legal 1-way DAG. See [README.md](README.md) for the
caller overview; docstrings own internal symbol contracts.

## Tiers, boundaries, and non-goals

- **Tier 1 (`tier = 1` components in `architecture.toml`, plus
  `architecture.toml`, `Cargo.toml`, `pyproject.toml`, `tools/`):** single-boundary validation on untrusted checkpoints (header size,
  JSON depth, path/symlink containment, `FileFingerprint`), exact safety
  invariants on every `unsafe` block and raw-pointer FFI/`ctypes` handoff,
  deterministic partial-failure cleanup, negative + red-first tests.
- **Tier 2 (`tier = 2` in `architecture.toml`):** narrow, concrete facades;
  defer quantized math, GPU slot-cache directory kernels, capability probes, and
  tensor validation to `piper-kernels` and PyTorch. Structural DAG and Python
  hygiene rules are enforced with fix hints by `tools/check_architecture.py` and
  `tests/test_architecture.py`.
- **Tier 3 (`tests/`):** assert observable contracts (`FakeGpuRuntime` on CPU CI
  + live GPU tests on hardware); no `time.sleep` polling.
- **Zero status-quo bias (end-state clarity > small diffs):** existing code has
  zero presumption of being right. Unless a constraint is explicitly documented,
  if code you touch isn't immediately, obviously clean at a glance, treat it as
  broken design—never rationalize or patch around it. Rewriting is near-free and
  verified by CI; tear out and replace weak designs cleanly within your task's
  scope rather than settling for minimal diffs.
- **Pre-1.0 & root causes:** keep components concrete and single-config (no
  legacy shims, wrappers, or migration paths). Reproduce before editing and fix
  bugs at the owner by simplifying/deleting rather than bolting on patches
  (prove fixes with red-first tests).
- **Stop and ask before:** breaking public Python API or exported checkpoint
  contracts, re-introducing explicit non-goals (hidden `nn.Module` forward
  hooks, GGUF, Apple MPS, model-level cache orchestration, mid-forward VRAM
  resizing), widening `HostStore` / `ModelLoader` / `StateCache` /
  `CollectiveGroup` for one architecture's quirk, duplicating
  `piper-kernels`/PyTorch validation, reaching into private `piper_kernels` or
  PyTorch internals, or folding cross-repo refactors into a focused task.

## Non-obvious invariants

- **Single wheel per OS, zero GPU SDK at build time:** dynamically load
  `cudart` / `amdhip64` at runtime on Linux and Windows; never link CUDA/ROCm
  toolkits at compile time.
- **DMA & buffer lifetimes:** never overwrite a GPU streaming buffer/slot or
  evict, unpin, or free a pinned/pageable host chunk or `MappedHostBuffer` while
  any GPU kernel or async H2D DMA ticket/event referencing it may be in flight.
- **CUDA/HIP Graph safety:** `stream_slices()`, `StateCache.put()` / `fetch()`,
  and captured `ModelLoader` `stream_blocks()` / `use_block()` paths must do
  zero host syncs during capture/replay. Never call `is_stream_complete` or drop
  `MappedHostBuffer` handles while capturing (`hipHostFree`/`cudaFreeHost`
  invalidates capture).
- **Step-boundary mutations:** `ModelLoader.unload()` / `load()` / `rebalance()` / `close()`,
  `StateCache.unload()` / `load()` / `delete()` / `reset()` / `close()`,
  `HostStore.set_budgets()`, and `CollectiveGroup.reset()` / `close()`
  synchronize in-flight GPU work before mutating or freeing backing buffers.
- **Inference-mode safety:** allocate internal mutable GPU control/state buffers
  under `torch.inference_mode(False)` so later `reset()`/`zero_()` calls work
  even when constructed inside `torch.inference_mode()`.

## Naming

Search [vocabulary/verbs.toml](vocabulary/verbs.toml) and
[vocabulary/terms.toml](vocabulary/terms.toml) (enforced across Rust + Python
components by `tools/check_vocabulary.py`) before introducing a new shared name.
Acronyms (`GPU`, `VRAM`, `DMA`, `FFI`, `IO`, `LRU`) are fine; avoid non-universal
abbreviations (only cross-language universal terms belong in the dictionaries).

- **Terms:**
  - `entry`: logical item in `HostStore` / `StateCache` (`entry_id`, `entry_bytes`)
  - `slot`: physical VRAM cache spot (`slot_map`, `SlotDirectory`), `HostMailbox` ring slot, or `TicketRing` index (never a `QuantizedWeight` storage field)
  - `buffer`: transfer/staging memory (`raw_buffer`, `TableBuffer`, `MappedHostBuffer`, `StateBuffer`)
  - `chunk`: raw host RAM slab in `HostStore` (`ChunkArena`)
  - `slab`: `HostMailbox` / `RowStore` per-field tensor plane
  - `segment`: sub-tensor transfer piece when streaming a large tensor through `HostMailbox`
  - `pinned` = CPU page-locked RAM only; `resident` = GPU VRAM only (never use `pinned` for GPU residency)
- **Conventions:**
  - `max_*` upper bounds/budgets (`max_vram_bytes`, `max_table_cache_bytes`, `max_slab_bytes`, `max_cache_bytes`), `num_*` instantaneous gauge counts, bare plurals for monotonic counters (`hits`, `misses`, `disk_reads`) and ID collections, `*_bytes` byte sizes, `*_pointer` raw pointers/device addresses, `is_*` boolean predicates (`is_loaded`, `is_closed`, `is_stream_complete`).
  - Execution verbs: `use_*` context manager, `stream_*` iterator, `lookup_*` direct return; stateful resources (`ModelLoader`, `StateCache`, `CollectiveGroup`, `MappedHostBuffer`) expose `close()` and `is_closed`, and resource context managers (`ModelLoader`, `StateCache`, `CollectiveGroup`) close on `__exit__`.
  - Leading `_` on internal modules (`_*.py`) and module-private helpers (package-internal exports from `_*.py` stay unprefixed).

## Validation, reviews, and shipping

- **Checks (canonical runner shared with CI):**
  - Outer gate: `uv run --no-sync python tools/check.py` (`rust` + `python`;
    suites: `rust`, `python`, `docs`, `miri`, `audit`). Use `docs` for doc-only
    edits; run `audit` whenever `uv.lock` or `Cargo.lock` changes (commit
    lockfiles and respect the 7-day cooldown in `.github/dependabot.yml`).
  - Regenerate `ARCHITECTURE.md`:
    `uv run --no-sync python tools/check_architecture.py --write-doc --report`.
  - Vocabulary inventory report:
    `uv run --no-sync python tools/check_vocabulary.py --report`.
  - Intentional public API change:
    `UPDATE_API_SNAPSHOT=1 uv run --no-sync pytest tests/test_architecture.py`.
  - Live GPU / FFI paths (when hardware is available):
    `VIRTUAL_ENV=.venv-rocm .venv-rocm/bin/maturin develop --release && HIP_VISIBLE_DEVICES=0,1 .venv-rocm/bin/pytest tests -v`.
  - Report exact checks run and any unexercised hardware/OS paths (CUDA, ROCm,
    Windows WDDM).
- **Blind Pass 2 (Simplify-after-Green):** once Pass 1 is green on non-trivial
  changes (features, refactors, multi-file, or Tier-1 edits), launch a blind
  fresh-context subagent given only the task goal, `git diff`, and check command
  (never Pass 1's conversation) to zoom out, cut speculative machinery, verify
  Tier-1 safety/concurrency lifetimes, and re-run checks. Skip for tiny local
  edits.
- **Commits, PRs, releases:** imperative commit subject `<= 72` chars with **no
  type prefix** (`feat:`/`fix:`/`chore:` belong in `CHANGELOG.md`) + body
  wrapped at 72 chars explaining *why*. PRs state **Problem**, **Change**,
  **Safety / Lifetimes** (Tier-1/concurrency), and **Validation**. Releases bump
  `pyproject.toml` (PEP 440, e.g. `0.2.0rc10`), `Cargo.toml` (SemVer, e.g.
  `0.2.0-rc.10`), and `CHANGELOG.md` (`## [<version>]`), refresh `Cargo.lock` +
  `uv.lock`, push `main`, then push annotated tag `v<version>`.
