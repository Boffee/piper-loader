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
- **Unified 3-tier `HostStore`** shared across models, `StateCache`s, and 2–4
  local GPUs:
  - **Pinned RAM:** Portable pre-pinned chunk arena ranked by access frequency
    (`freq: 0..=7`), mapped into GPU UVA when supported for zero-copy
    `HostMailbox` GPU reads/writes.
  - **Pageable RAM:** OS-managed pageable chunk arena using remaining system RAM
    (critical for Windows WDDM, fast model switching, and lossless
    `pinned <-> pageable` spilling of live runtime state).
  - **Direct NVMe + I/O Buffer Ring:** Multi-threaded `O_DIRECT` /
    `FILE_FLAG_NO_BUFFERING` reads streamed through sticky pre-pinned I/O buffers.
- **Two unified GPU memory primitives:**
  - `ModelLoader` + `stream_blocks(blocks, loader, prefetch=...)` /
    `use_block(module, loader)` / `stream_slices(module, loader, ids)` /
    `stream_rows(tables, loader, ids)` / `lookup_rows(table, loader, ids)` —
    unified read-only `nn.Module` weight loader covering resident weights,
    whole-block `offload_blocks` (with `num_block_buffers` and `block_stats`),
    GPU-indexed EWMA `offload_slices` (auto-grouped by layout with
    `max_active_slices`, optional permanently resident `resident_slices`, and
    double-buffered prefill wave streaming over `HostStore` + `HostMailbox` +
    `piper_kernels.cache.SlotDirectory`), and unified `offload_tables`
    participating in `vram_bytes` (keeping tables resident in VRAM when budget
    allows, spilling tables first to shared `S3FifoRowCache` / Direct NVMe +
    `HostMailbox` streaming when tight). Supports a single `vram_bytes` budget,
    `set_vram_bytes`, `unload`, `close`, `set_adapters`,
    `torch.compile(fullgraph=True)`, and monolithic CUDA/HIP Graph capture with
    zero hidden `nn.Module` hooks.
  - `StateCache` — general read/write **exclusive** fixed-size GPU + `HostStore`
    cache for runtime inference state (e.g. KV cache entries, latent pages,
    recurrent states) backed by full VRAM or GPU-driven `SlotDirectory`
    (`policy="s3_fifo"`) + `HostMailbox`. Packs all fields of each entry into
    one contiguous 64B-aligned byte record for single-burst PCIe transfers,
    consuming zero host RAM for VRAM-resident entries and ~1× peak host RAM on
    `unload(preserve=True)`. Exposes `load(vram_bytes=...)`,
    `unload(preserve=False)` (frees VRAM/host state directly by default, or
    streams occupied entries into cooled `HostStore` entries with
    `preserve=True` for lossless `pinned -> pageable` demotion under weight
    pressure), `views`, `slot_map`, `allocate_buffer()`, `put()`, `fetch()`, and
    `reset()`.
- **Format-agnostic quantized & online adapter bridge:** plugs into
  `piper-kernels` `QuantizedWeight` transcode and in-place multi-LoRA / delta /
  complete-value (`Adapter(deltas=..., values=...)`, including arbitrary-shape
  and quantized resident replacement) / per-path strength / `meta` / broadcast
  merge with `adapter_epoch` hot-swap.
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
