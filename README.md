# Piper Loader

End-to-end weight loading, multi-tier host/NVMe caching, GPU streaming, and
online LoRA hot-swapping for **Piper Engine**.

- **Rust core + thin Python wrapper** (`maturin` / `PyO3`), single wheel per OS
  covering **Linux + Windows** and **NVIDIA (CUDA) + AMD (ROCm/HIP)** via
  runtime dynamic loading of `cudart` / `amdhip64` (no build-time GPU SDK).
- **Disk-native `.safetensors` ingestion** (single + sharded index, file-identity
  fingerprinting, metadata-only `FileSlice.reshape()`, zero-read `dim=0`/`dim=1`
  `narrow`/`split` with windowed sequential NVMe reads, format-agnostic
  `piper_quantization` v3 checkpoint folding/export via `open_checkpoint()` and
  `prepare_quantized_export()`, and `QuantizedSpec.narrow`/`split` for SP/TP/EP
  sharding) plus optional in-memory CPU tensor registration.
- **Unified 3-tier `HostStore`** shared across models and 2–4 local GPUs:
  - **Tier 2a:** Portable pre-pinned slab arena ranked by H2D transfer heat.
  - **Tier 2b:** Private pageable slab arena using remaining system RAM
    (critical for Windows WDDM and fast Diffusion ↔ LLM model switching).
  - **Direct NVMe + Bounce Ring:** Multi-threaded `O_DIRECT` /
    `FILE_FLAG_NO_BUFFERING` reads streamed through a sticky pre-pinned ring.
- **Two GPU loaders on one deli-ticket event ring:**
  - `ModelLoader` + `stream(blocks, loader, next=...)` / `use(module, loader)` —
    unified dense-first loader covering both dense module streaming (`load(vram_budget=...)`,
    `set_vram_budget`, `unload`, overlapped ping-pong streaming backed by
    `HostStore.transfer_batch`, no hidden `nn.Module` hooks) and auto-bucketed
    sparse expert `SlabPool`s via `slab_paths` / `slab_groups` (`slab_views()`,
    `slab_waves()`, `promote()`, and turn-pause intra- + cross-pool `rebalance()`
    under one `vram_budget`).
  - `SlabPool` + `SlotSchema` — unified CUDA/HIP Graph-safe sparse weight pool
    covering full-VRAM (500+ TPS), hybrid exclusive VRAM + GPU-mapped pinned
    host (`1.0x` placement), and 0-VRAM modes through one `load(vram_budget=...)`
    / `views()` -> `SlabViews` / `unload()` lifecycle, unified exact-EWMA
    step-boundary `promote()` (pipelined spare-slot swaps, zero CPU `memcpy`,
    zero graph recapture, poison-on-failure recovery), turn-pause cross-class
    `rebalance()` + `marginal_gain_per_mb()` / `marginal_loss_per_mb()`,
    format-agnostic zero-copy 3-D `QuantizedWeight.from_storage()` views
    (driven by `variable_storage_slots`), and prefill scratch `waves()`
    streaming directly from pinned host.
- **Format-agnostic quantized & online adapter bridge:** plugs into
  `piper-kernels` `QuantizedWeight` transcode and in-place multi-LoRA / dense /
  per-path strength / `meta` / broadcast merge with `adapter_epoch` hot-swap.
- **Single-process multi-GPU `CollectiveGroup`:** bridges dynamic `cudart` /
  `amdhip64` FFI (full-mesh P2P enablement, RAII mapped coherent pinned host
  buffers, and Windows WDDM stream flushes) with `piper_kernels.collectives`
  for CUDA/HIP Graph-safe 2–4 GPU `all_reduce` (including fused epilogues),
  `reduce_scatter`, `all_gather`, and `barrier`.

## Development

See [AGENTS.md](AGENTS.md) for engineering rules and
[docs/development.md](docs/development.md) for full setup, review, and release
instructions.

```bash
# Run pure-Rust core tests (CPU, uses FakeGpuRuntime)
cargo test --workspace

# Build & install Python extension into local uv venv
uv sync --dev
uv run maturin develop

# Run Python test suite, lint, and typecheck
uv run pytest tests -q
uv run ruff check .
uv run pyright
```
