# Piper Loader

End-to-end weight loading, multi-tier host/NVMe caching, GPU streaming, and
online LoRA hot-swapping for **Piper Engine**.

- **Rust core + thin Python facade** (`maturin` / `PyO3`): single wheel per OS
  covering **Linux + Windows** and **NVIDIA (CUDA) + AMD (ROCm/HIP)** via
  runtime dynamic loading of `cudart` / `amdhip64` (no build-time GPU SDK).
- **Disk-native `.safetensors` ingestion:** single and sharded checkpoints with
  file-identity fingerprinting, metadata-only `FileTensor` reshaping and
  `dim=0`/`dim=1` slicing (`narrow`, `split`, `unbind`, `cat`, `stack`),
  format-agnostic `piper_quantization` v3 folding/export (`open_checkpoint()`,
  `unfold_quantized_checkpoint()`, `QuantizedWeightSpec`), and optional in-memory CPU
  tensor registration.
- **Unified 3-tier `HostStore`** shared across models, `StateCache`s, and 2–4
  local GPUs:
  - **Pinned RAM:** portable pre-pinned chunk arena with frequency-gated
    eviction and GPU UVA mapping when supported for zero-copy GPU transfers.
  - **Pageable RAM:** OS-managed chunk arena for fast model switching, Windows
    WDDM headroom, and lossless spilling of live runtime state.
  - **Direct NVMe + I/O buffer ring:** multi-threaded `O_DIRECT` /
    `FILE_FLAG_NO_BUFFERING` reads streamed through sticky pre-pinned buffers.
- **Two unified GPU memory primitives:**
  - `ModelLoader` + `stream_blocks()`, `use_block()`, `stream_slices()`,
    `prefetch_slices()`, `stream_rows()`, `lookup_rows()`, and `prefetch_rows()` — read-only
    `nn.Module` weight loader supporting resident weights, whole-block
    offloading (`offload_blocks`), GPU-indexed slice offloading
    (`offload_slices`) under `max_vram_bytes`, and always-offloaded row-table
    streaming (`offload_tables`). Supports live
    re-sizing via `load(max_vram_bytes=...)`, between-turn mixed-bitrate tier
    rebalancing via `rebalance()`, `unload()`, `close()`, `set_adapters()`, compiled
    inner/block modules (`torch.compile(fullgraph=True)`), and CUDA/HIP Graph
    capture with zero hidden `nn.Module` hooks.
  - `StateCache` — read/write exclusive fixed-size GPU + `HostStore` cache for
    runtime inference state (e.g. KV cache entries, latent pages, recurrent
    states) supporting full-VRAM and GPU-driven offloaded execution,
    `load(max_vram_bytes=...)`, `unload(preserve=...)`, `close()`, `compute_entry_bytes()`,
    `allocate_buffer()`, `put()`, `fetch()`, `delete()`, and `reset()`.
- **Format-agnostic quantized & online adapter bridge:** integrates with
  `piper-kernels` `QuantizedWeight` transcoding and online multi-LoRA, delta,
  and complete-value (`Adapter(deltas=..., values=...)`) merging with
  per-path strengths and hot-swapping.
- **Single-process multi-GPU `CollectiveGroup`:** bridges dynamic `cudart` /
  `amdhip64` FFI (full-mesh P2P, RAII mapped host buffers, Windows WDDM stream
  flushes) with `piper_kernels.collectives` for CUDA/HIP Graph-safe 2–4 GPU
  `all_reduce`, `reduce_scatter`, `all_gather`, and `barrier`.

## Development

See [AGENTS.md](AGENTS.md) for engineering invariants, validation, and release
rules, and [ARCHITECTURE.md](ARCHITECTURE.md) for the module DAG.

```bash
uv sync --dev
uv run --no-sync python tools/check.py
```
