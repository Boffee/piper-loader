# Development

Reference for Piper Loader's build/validation commands, subsystem layout,
documentation ownership, risk-triggered reviews, and commit/release conventions.
Start with [AGENTS.md](../AGENTS.md) for containment tiers and safety rules.

## Setup and validation

```bash
# Rust core checks (CPU, uses FakeGpuRuntime)
cargo fmt --all -- --check
cargo test -p piper-loader-core
cargo clippy -p piper-loader-core --all-targets -- -D warnings
cargo clippy --lib -- -D warnings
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
```

- **Inner loop vs. outer gate:** iterate on targeted `cargo test` / `pytest`
  cases, then run the full Rust + Python suite once before finishing (skip
  runtime suites for doc-only changes; verify links, paths, and anchors instead).
- **Hardware coverage:** report every affected hardware/OS path that could not
  be exercised locally (e.g. NVIDIA CUDA, AMD ROCm/HIP, Windows WDDM).
- **Lockfiles & CI:** commit `Cargo.lock` and `uv.lock` whenever versions or
  dependencies change. [ci.yml](../.github/workflows/ci.yml) runs Rust and
  Python checks on `ubuntu-latest` and `windows-latest` plus Miri on
  `ubuntu-latest`;
  [release.yml](../.github/workflows/release.yml) builds `manylinux_2_28_x86_64`
  and `win_amd64` wheels + `sdist` with `--locked`, smoke-tests with runtime
  deps, runs `twine check --strict`, publishes to PyPI via Trusted Publishing,
  and creates the GitHub Release.

## Architecture

| Subsystem | Tier | Owns | Main source |
|---|---|---|---|
| Checkpoint indexing | 1 | Handle-free `.safetensors` single/sharded parsing, depth/path bounds, `FileFingerprint`, metadata-only `reshape`, `dim=0`/`dim=1` `narrow`/`split`, format-agnostic `piper_quantization` v3 envelope (`open_checkpoint`, `fold_quantized_checkpoint`, `prepare_quantized_export`), `QuantizedSpec` sharding | `crates/piper-loader-core/src/safetensors.rs`, `src/piper_loader/checkpoint.py` |
| Direct I/O & host memory | 1 | `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` contiguous and windowed strided/gather reads, pure CPU/NVMe multi-table `RowStore` (`io_uring`/IOCP/`S3FifoRowCache` over `FileSlice` or fixed-row `QuantizedSpec` with shared shard FDs), aligned pinned/pageable host chunks, OS/cgroup/WDDM budget probing (`default_ram_budgets`) | `crates/piper-loader-core/src/{direct_io,async_page_io,row_cache,row_store,host_memory}.rs` |
| GPU FFI & sync | 1 | Dynamic `cudart`/`amdhip64` loader (incl. `host_register_mapped`), `TicketRing`, P2P enablement, RAII `MappedHostBuffer`, `FakeGpuRuntime` | `crates/piper-loader-core/src/{gpu_ffi,ticket_ring}.rs` |
| Unified 3-tier host store | 1 | Shared pinned/pageable/NVMe `HostStore` (strictly layered `ram_cache` owning private `chunk_arena` with UVA-mapped pinned chunks and non-discardable mutable `EntryBacking::State`, `io_ring`, owned per-device `TicketRing` cache, `mailbox_stager` / `MailboxStager` + `HostStateMap`, and transport), sticky `IoBufferRing`, frequency-gated LRU (`freq: 0..=7`) with `cool_entries()` and `reserve_pinned_for*()`, packed 1-DMA records | `crates/piper-loader-core/src/host_store/`, `src/piper_loader/host_store.py` |
| PyO3 extension | 1 | GIL-released Rust↔Python boundary (`_core`) and type stubs | `src/lib.rs`, `src/piper_loader/_core.pyi` |
| Unified model loader | 2 | `ModelLoader` (`load`, `set_vram_bytes`, `unload`, `close`, `set_adapters`, `offload_blocks` / `stream_blocks` / `use_block` / `block_stats`, `offload_slices` / `stream_slices` with `max_active_slices` & `resident_slices` over `SlotDirectory` + `HostMailbox` + `cache_exchange_slabs_`, `offload_tables` / `stream_rows` / `lookup_rows` / `table_stats` with `vram_bytes` residency and `table_cache_bytes`) over `HostStore` + `MailboxStager` + `RowStore` | `src/piper_loader/{model_loader,_blocks,_slices,_tables}.py` |
| Runtime state cache & packing | 2 | `StateCache` (general read/write exclusive fixed-size runtime state cache over `HostStore`: all-VRAM or `SlotDirectory(policy="s3_fifo")` + `HostMailbox` with zero-copy `StateBuffer`, chunked occupied-only `unload(preserve=True)` into cooled `HostStore` entries, and ~1× peak RAM live `load()` resize) and shared 64B-aligned record packing | `src/piper_loader/{_packing,state_cache}.py` |
| Quantized & adapters | 2 | `piper-kernels` `QuantizedWeight` transcoding bridge and online multi-LoRA / delta / complete-value merge | `src/piper_loader/{_quantized,adapters}.py` |
| Multi-GPU collectives | 2 | `CollectiveGroup` P2P/`host_mapped` allocation, warmup, WDDM flush, poison/reset lifecycle | `src/piper_loader/collectives.py` |
| Tests | 3 | Deterministic CPU (`FakeGpuRuntime`) and live CUDA/ROCm GPU contract suites | `tests/test_*.py` |

## Naming vocabulary

Keep names aligned to one meaning per word (named for what they *are*, not what downstream engines or kernels use them for):

- **Top-level storage primitives:** `HostStore` (unified pinned/pageable RAM + NVMe store for discardable weights and non-discardable runtime state) → `ModelLoader` (read-only GPU weights via `offload_blocks`, `offload_slices`, `offload_tables`) and `StateCache` (read/write exclusive GPU ↔ `HostStore` runtime state entries).
- **Memory terms:** `entry` (logical indexed item `0..N-1`), `slot` (physical GPU VRAM cache parking spot mapped via `slot_map`), `buffer` (temporary transfer/staging memory, e.g. `num_io_buffers`, `num_block_buffers`, `StateBuffer`), `chunk` (large raw host RAM allocation block, e.g. `chunk_bytes`, `ChunkArena`).
- **Location terms:** `pinned` always means CPU page-locked RAM; `resident` always means GPU VRAM (`num_resident_blocks`, `num_resident_tables`, `resident_slices`).
- **Type conventions:** `num_*` for object counts (`int`), `max_*` for upper bounds/budgets (`int`), `*_bytes` for byte sizes (`int`), bare plural inputs for item/ID collections, and leading `_` on all internal Python modules and helpers.

## Documentation ownership

Edit in place with one owner per explanation; keep implementation plans and
review logs out of repo docs.

| Document | Owns |
|---|---|
| [README.md](../README.md) | Package overview, capabilities, quick dev commands |
| [AGENTS.md](../AGENTS.md) | Containment tiers, stop-and-ask tripwires, non-obvious invariants, review/validation policy |
| `docs/development.md` | Setup/validation commands, subsystem table, review criteria, commit/release rules |
| [CHANGELOG.md](../CHANGELOG.md) | Caller-observable changes under `## [Unreleased]` and tagged releases |
| Rust & Python docstrings | Internal symbol contracts, safety preconditions, lock/lifetime rules |

## Writing tests

- **Test contracts, not private plumbing:** assert observable outputs, byte
  equivalence, error contracts, and resource cleanup (`live_mapped_allocs == 0`,
  `registered_regions == 0`) rather than monkeypatching private globals.
- **Deterministic CPU coverage:** exercise every Tier-1 safety invariant, error
  rollback, and lifecycle transition on `FakeGpuRuntime` so GitHub Actions CPU
  runners on Linux and Windows catch regressions without physical GPUs.
- **Live GPU coverage:** verify real `cudart`/`amdhip64` symbol loading, async
  transfers, CUDA/HIP Graph capture & multi-replay, quantized transcode/merge,
  and 2-GPU collectives/SP fan-out on hardware when available.
- **No `time.sleep` polling:** synchronize worker threads with `threading.Event`,
  barriers, or stream/device syncs.

## Reviews

Run fresh-context review passes only when triggered by the diff; verify every
claim against code before changing anything:

1. **Security & `unsafe` FFI / Memory Safety (Tier-1 / `unsafe` / dependency changes only):**
   untrusted header/path/symlink bounds, integer overflows on offsets/strides,
   `unsafe` pointer validity and alignment, symbol ABI parity across CUDA and
   HIP on Linux and Windows, MSRV `1.88` compliance, and zero resource leaks on
   error paths.
2. **Concurrency, DMA & Lifecycles (locks, threads, streams/events, P2P/mapped buffers, or reset/close changes only):**
   data races, device-context save/restore across threads, cross-stream
   visibility after init/reset, in-flight DMA/kernel access vs. buffer free or
   eviction, CUDA/HIP Graph capture hazards (no host sync or `stream_query`
   during capture), and poison/timeout recovery invariants.
3. **Simplicity & Deletion (always — lightweight self-check):**
   flag duplicated upstream validation (already enforced by `piper-kernels` or
   PyTorch), dead code, unnecessary wrapper indirection, and quirks pushed into
   shared layers. Present broader cleanups in tiers (**small local cleanup** vs.
   **deeper/breaking contract simplification**) with payoffs for the user.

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
