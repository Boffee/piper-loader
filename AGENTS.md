# Piper Loader — Engineering Rules

- **Scope:** Built exclusively for Piper Engine on Linux + Windows with NVIDIA
  (CUDA) and AMD (ROCm/HIP). No third-party `nn.Module` forward hooks, no GGUF,
  no Apple MPS, no mid-forward VRAM budget resizing.
- **Ownership boundary:** PyTorch owns VRAM allocations (`torch.empty`); Rust
  owns checkpoint byte ranges, Tier 2a/2b/NVMe host memory, cache metadata,
  H2D/D2D transfers, and deli-ticket GPU event synchronization. `piper-kernels`
  owns quantized math, GPU transcoding, and in-place LoRA merge kernels.
- **Safety invariants:**
  - Never overwrite a GPU slot until its `last_reader_ticket` has completed on
    the copy stream.
  - Never release/evict a Tier 2a/2b host slab span while an async H2D DMA
    referencing it is in flight.
  - Clear host-synchronized ready tickets on full-VRAM load so CUDA/HIP Graph
    capture streams never execute cross-stream waits.
  - Restrict `resize()` and budget shrinks to step/request boundaries.
- **Validation:** Run `cargo test --workspace`, `cargo clippy --workspace --all-targets`,
  `uv run pytest tests -q`, `uv run ruff check .`, and `uv run pyright`.
