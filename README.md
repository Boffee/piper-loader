# Piper Loader

End-to-end weight loading, multi-tier host/NVMe caching, GPU streaming, and
online LoRA hot-swapping for **Piper Engine**.

- **Rust core + thin Python wrapper** (`maturin` / `PyO3`), single wheel per OS
  covering **Linux + Windows** and **NVIDIA (CUDA) + AMD (ROCm/HIP)** via
  runtime dynamic loading of `cudart` / `amdhip64` (no build-time GPU SDK).
- **Disk-native `.safetensors` ingestion** (single + sharded index, file-identity
  fingerprinting, metadata-only `FileSlice.reshape()`, zero-read `dim=0`/`dim=1`
  `narrow`/`split`/`unbind`/`cat`/`stack` with windowed sequential NVMe reads,
  format-agnostic `piper_quantization` v3 checkpoint folding/export via
  `open_checkpoint()` and `prepare_quantized_export()`, `QuantizedSpec`
  `narrow`/`split`/`unbind`/`cat`/`stack`/`align_storage_layout`/`read_cpu`/`to_meta`,
  and format-agnostic `cat_checkpoint_values()` / `stack_checkpoint_values()`)
  plus optional in-memory CPU tensor registration.
- **Unified 3-tier `HostStore`** shared across models and 2–4 local GPUs:
  - **Pinned RAM:** Portable pre-pinned slab arena ranked by H2D transfer heat.
  - **Pageable RAM:** OS-managed pageable slab arena using remaining system RAM
    (critical for Windows WDDM and fast Diffusion ↔ LLM model switching).
  - **Direct NVMe + Bounce Ring:** Multi-threaded `O_DIRECT` /
    `FILE_FLAG_NO_BUFFERING` reads streamed through a sticky pre-pinned ring.
- **Three simple GPU memory primitives on one deli-ticket event ring:**
  - `ModelLoader` + `stream(blocks, loader, next=...)` / `use(module, loader)` —
    dense/DiT `nn.Module` loader (`load(vram_bytes=...)`, `set_vram_bytes`,
    `unload`, `close`, `set_adapters`, `offload_tables` / `table()` returning
    disk-backed `RowTable`, typed `stats -> ModelLoaderStats`, overlapped
    ping-pong streaming over `HostStore` with CUDA/HIP Graph capture support,
    no hidden `nn.Module` hooks).
  - `WeightCache` — read-only indexed weight bank (MoE experts, embeddings, LoRAs)
    backed by full VRAM when it fits or GPU-driven `piper_kernels.cache.SlotCache`
    (`mode="exclusive"`, `policy="ewma"`, persistent inclusive scratch, optional
    resident-only `pinned_items`) when offloaded. Exposes one zero-copy `views` dict
    (`QuantizedWeight.from_storage()` or plain tensors), Graph/compile-safe
    `fetch(ids) -> slot_ids`, `rebalance()`, `reset_scores()`, and wave streaming
    (`plan_waves()`, `stage_wave(..., double_buffer=...)`,
    `iter_waves(..., double_buffer=...)`, `clear_scratch()`) with zero
    `if offloaded:` branching in models.
  - `PageCache` — format- and attention-agnostic read/write fixed-size paged
    cache (Trellis KV pages, plain BF16/FP8 KV pages, MLA latents) backed by
    full VRAM or GPU-driven `SlotCache` (`mode="inclusive"`, `policy="s3_fifo"`).
    Packs all fields of each page into one contiguous 64B-aligned `TieredSlab`
    for single-burst PCIe UVA transfers, exposing `load(vram_bytes=...)`,
    non-destructive `unload()` (parks live pages in pageable CPU RAM for
    seamless restore across VRAM/offload modes), `close()`, `views`,
    `slot_map`, `allocate_staging()`, `put()`, `fetch()`, and `reset()`.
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
