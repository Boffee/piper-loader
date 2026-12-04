# Changelog

All notable changes to Piper Loader are documented here.

## [Unreleased]

### Added

- Multi-GPU `CollectiveGroup` lifecycle manager (`piper_loader.CollectiveGroup`)
  bridging runtime-loaded `cudart`/`amdhip64` FFI (P2P probe/enablement, RAII
  `MappedHostBuffer` with portable/mapped/coherent flags, and WDDM
  `stream_query` flushes) with `piper_kernels.collectives` for 2–4 local GPUs.

## [0.1.0rc1] - 2026-12-03

### Added

- Initial Rust-core + thin Python (`maturin` / `PyO3`) release of `piper-loader`
  for Piper Engine on Linux and Windows with NVIDIA (CUDA) and AMD (ROCm/HIP)
  runtime dynamic loading (`cudart` / `amdhip64`, zero build-time GPU SDK).
- Handle-free `.safetensors` single and sharded index parser (`SafetensorsIndex`,
  `FileSlice`) with depth-bounded JSON checks, optional symlink containment,
  OS `FileFingerprint` mutation checks, and zero-copy dim-0 `narrow`/`split`
  for SP/TP/EP sharding.
- Unified 3-tier `HostStore` shared across models and 1-4 local GPUs:
  portable-pinned Tier 2a slabs ranked by H2D transfer heat, Tier 2b private
  pageable slabs (for Windows WDDM and paused model caching), multi-threaded
  Linux `O_DIRECT` / Windows `FILE_FLAG_NO_BUFFERING` direct I/O with buffered
  fallback, sticky Bounce Ring, 2-hit scan resistance, and 1-DMA packed records.
- Monotonic deli-ticket GPU event ring (`TicketRing`) and deterministic CPU
  `GpuRuntime.fake()` backend for GPU-free CI testing.
- `UnitLoader` (`use_unit(name, prefetch=...)`, `install_all()`, selective
  `set_adapters()`) for DiTs and dense LLM models with `adapter_epoch` hot-swap
  and zero-overhead CUDA/HIP Graph capture in all-resident mode.
- Format-agnostic `piper-kernels` `QuantizedWeight` storage and GPU transcoding
  bridge (`QuantizedSpec`, `ConvRotInt8Tensor`, `ConvRotTrellisTensor`) plus
  online multi-LoRA, dense delta, per-path strength, optional `meta`, broadcast
  FP, and quantized in-place merge support routed through `HostStore` Tier 2a.
- 1-DMA packed MoE `ExpertPool` (`SlotSchema`, `ResidentExpertViews`,
  `ExpertWave`) supporting full-VRAM CUDA/HIP Graph sessions (`resident_views`),
  zero-stall 50/50 partial offload (`stage_misses` with live GPU `expert_to_slot`),
  hit-first `waves()`, prefill scratch isolation (`bypass=True`), `prefetch()`,
  `pin()`/`unpin()`, step-boundary `resize()`, and pluggable Rust eviction
  policies (`s3_fifo`, `w_tinylfu`, `lru`).
