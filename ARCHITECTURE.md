<!-- AUTO-GENERATED from architecture.toml by tools/check_architecture.py. -->
<!-- Do not edit by hand; run: uv run --no-sync python tools/check_architecture.py --write-doc -->

# Architecture

Piper Loader enforces a closed-world, strictly acyclic Rust + Python module DAG defined in [`architecture.toml`](architecture.toml) and verified in CI by [`tools/check_architecture.py`](tools/check_architecture.py).

## Unified Layered Dependency DAG

Dependencies flow strictly top-to-bottom from the Python API through the PyO3 FFI boundary to Rust primitives (transitive shortcuts omitted in the diagram; exact direct dependencies are listed in the table below).

```mermaid
flowchart TD
    subgraph layer_python_api["python_api"]
        py_collectives["py_collectives"]
        py_init["py_init"]
        py_model_loader["py_model_loader"]
        py_state_cache["py_state_cache"]
    end
    subgraph layer_python_engines["python_engines"]
        py_adapters_impl["py_adapters_impl"]
        py_blocks["py_blocks"]
        py_quantized["py_quantized"]
        py_slices["py_slices"]
        py_staging["py_staging"]
        py_tables["py_tables"]
    end
    subgraph layer_python_primitives["python_primitives"]
        py_adapters["py_adapters"]
        py_checkpoint["py_checkpoint"]
        py_host_store["py_host_store"]
        py_packing["py_packing"]
    end
    subgraph layer_ffi_boundary["ffi_boundary"]
        ffi_core["ffi_core"]
    end
    subgraph layer_rust_runtime["rust_runtime"]
        rust_host_store["rust_host_store"]
        rust_row_store["rust_row_store"]
    end
    subgraph layer_rust_io["rust_io"]
        rust_async_page_io["rust_async_page_io"]
        rust_direct_io["rust_direct_io"]
        rust_io_pool["rust_io_pool"]
    end
    subgraph layer_rust_primitives["rust_primitives"]
        rust_error["rust_error"]
        rust_gpu_ffi["rust_gpu_ffi"]
        rust_host_memory["rust_host_memory"]
        rust_row_cache["rust_row_cache"]
        rust_safetensors["rust_safetensors"]
        rust_ticket_ring["rust_ticket_ring"]
    end
    ffi_core --> rust_host_store
    py_adapters --> py_checkpoint
    py_adapters_impl --> py_adapters
    py_adapters_impl --> py_quantized
    py_blocks --> py_adapters_impl
    py_checkpoint --> ffi_core
    py_checkpoint --> py_packing
    py_collectives --> py_staging
    py_host_store --> py_checkpoint
    py_init --> py_collectives
    py_init --> py_model_loader
    py_init --> py_state_cache
    py_model_loader --> py_blocks
    py_model_loader --> py_slices
    py_model_loader --> py_tables
    py_quantized --> py_staging
    py_slices --> py_staging
    py_staging --> py_host_store
    py_state_cache --> py_staging
    py_tables --> py_quantized
    rust_async_page_io --> rust_direct_io
    rust_direct_io --> rust_io_pool
    rust_direct_io --> rust_safetensors
    rust_gpu_ffi --> rust_error
    rust_host_memory --> rust_gpu_ffi
    rust_host_store --> rust_row_store
    rust_host_store --> rust_ticket_ring
    rust_io_pool --> rust_host_memory
    rust_row_cache --> rust_error
    rust_row_store --> rust_async_page_io
    rust_row_store --> rust_row_cache
    rust_safetensors --> rust_error
    rust_ticket_ring --> rust_gpu_ffi
```

## Subsystems

| Layer | Tier | Component | Path | Owns | Allowed deps |
|---|---|---|---|---|---|
| `python_api` | 2 | `py_collectives` | `src/piper_loader/collectives.py` | Single-process multi-GPU CollectiveGroup P2P/host_mapped mailbox manager | `ffi_core`, `py_host_store`, `py_staging` |
| `python_api` | 2 | `py_init` | `src/piper_loader/__init__.py` | Public package surface re-exporting all top-level classes, functions, and type aliases | `ffi_core`, `py_adapters`, `py_checkpoint`, `py_collectives`, `py_host_store`, `py_model_loader`, `py_state_cache` |
| `python_api` | 2 | `py_model_loader` | `src/piper_loader/model_loader.py` | Unified ModelLoader orchestrating resident weights, blocks, slices, tables, and adapters | `py_adapters`, `py_adapters_impl`, `py_blocks`, `py_checkpoint`, `py_host_store`, `py_packing`, `py_slices`, `py_tables` |
| `python_api` | 2 | `py_state_cache` | `src/piper_loader/state_cache.py` | Exclusive read/write StateCache over GPU VRAM and HostStore | `ffi_core`, `py_host_store`, `py_packing`, `py_staging` |
| `python_engines` | 2 | `py_adapters_impl` | `src/piper_loader/_adapters.py` | Internal adapter planning, HostStore registration, and in-place GPU merge engine | `py_adapters`, `py_checkpoint`, `py_host_store`, `py_quantized`, `py_staging` |
| `python_engines` | 2 | `py_blocks` | `src/piper_loader/_blocks.py` | Resident and whole-block GPU streaming pool with prefetch and graph capture | `py_adapters_impl`, `py_checkpoint`, `py_host_store`, `py_packing`, `py_quantized`, `py_staging` |
| `python_engines` | 2 | `py_quantized` | `src/piper_loader/_quantized.py` | Format-agnostic piper-kernels QuantizedWeight storage registration and transcode bridge | `py_checkpoint`, `py_host_store`, `py_staging` |
| `python_engines` | 2 | `py_slices` | `src/piper_loader/_slices.py` | GPU-indexed EWMA slice offload pool over SlotDirectory and HostMailbox | `py_checkpoint`, `py_host_store`, `py_packing`, `py_staging` |
| `python_engines` | 1 | `py_staging` | `src/piper_loader/_staging.py` | Internal host-to-GPU transfer helpers, StreamPair, OwnedWids, and MailboxHandle | `ffi_core`, `py_checkpoint`, `py_host_store`, `py_packing` |
| `python_engines` | 2 | `py_tables` | `src/piper_loader/_tables.py` | Unified row-table pool over Rust RowStore and HostMailbox | `ffi_core`, `py_checkpoint`, `py_host_store`, `py_packing`, `py_quantized`, `py_staging` |
| `python_primitives` | 2 | `py_adapters` | `src/piper_loader/adapters.py` | Declarative Adapter record and longest-prefix path strength resolution | `py_checkpoint`, `py_packing` |
| `python_primitives` | 1 | `py_checkpoint` | `src/piper_loader/checkpoint.py` | FileSlice, SafetensorsIndex, QuantizedSpec, and piper_quantization v3 envelope codec | `ffi_core`, `py_packing` |
| `python_primitives` | 1 | `py_host_store` | `src/piper_loader/host_store.py` | Public HostStore and GpuRuntime facades with ctypes/pointer validation | `ffi_core`, `py_checkpoint` |
| `python_primitives` | 2 | `py_packing` | `src/piper_loader/_packing.py` | Shared 64B-aligned record packing, target installation, and boundary validators | — |
| `ffi_boundary` | 1 | `ffi_core` | `src/gpu.rs`, `src/guards.rs`, `src/host_store.rs`, `src/lib.rs`, `src/mailbox.rs`, `src/piper_loader/_core.pyi`, `src/row_store.rs`, `src/safetensors.rs` | GIL-released PyO3 Rust <-> Python extension (_core) and type stubs | `rust_error`, `rust_gpu_ffi`, `rust_host_memory`, `rust_host_store`, `rust_row_store`, `rust_safetensors` |
| `rust_runtime` | 1 | `rust_host_store` | `crates/piper-loader-core/src/host_store` | 3-tier pinned/pageable/NVMe HostStore, chunk arena, I/O ring, MailboxStager, and HostStateMap | `rust_direct_io`, `rust_error`, `rust_gpu_ffi`, `rust_host_memory`, `rust_io_pool`, `rust_row_store`, `rust_safetensors`, `rust_ticket_ring` |
| `rust_runtime` | 1 | `rust_row_store` | `crates/piper-loader-core/src/row_store.rs` | Multi-table CPU/NVMe RowStore with shared shard FDs and S3-FIFO row caching | `rust_async_page_io`, `rust_direct_io`, `rust_error`, `rust_row_cache`, `rust_safetensors` |
| `rust_io` | 1 | `rust_async_page_io` | `crates/piper-loader-core/src/async_page_io.rs` | Platform async page I/O (io_uring on Linux, IOCP on Windows, threadpool fallback) | `rust_direct_io`, `rust_error`, `rust_host_memory`, `rust_io_pool`, `rust_safetensors` |
| `rust_io` | 1 | `rust_direct_io` | `crates/piper-loader-core/src/direct_io.rs` | O_DIRECT/FILE_FLAG_NO_BUFFERING contiguous, windowed strided/gather, and TensorSlice byte reads | `rust_error`, `rust_host_memory`, `rust_io_pool`, `rust_safetensors` |
| `rust_io` | 1 | `rust_io_pool` | `crates/piper-loader-core/src/io_pool.rs` | Bounded parallel file I/O worker pool with reusable aligned scratch buffers | `rust_error`, `rust_host_memory` |
| `rust_primitives` | 1 | `rust_error` | `crates/piper-loader-core/src/error.rs` | Core LoaderError enum and Result alias | — |
| `rust_primitives` | 1 | `rust_gpu_ffi` | `crates/piper-loader-core/src/gpu_ffi.rs` | Dynamic cudart/amdhip64 FFI loader, RAII MappedHostBuffer, P2P enablement, and FakeGpuRuntime | `rust_error` |
| `rust_primitives` | 1 | `rust_host_memory` | `crates/piper-loader-core/src/host_memory.rs` | Aligned pinned/pageable host memory allocations, alignment helpers, and OS/cgroup/WDDM budget probing | `rust_error`, `rust_gpu_ffi` |
| `rust_primitives` | 1 | `rust_row_cache` | `crates/piper-loader-core/src/row_cache.rs` | Scan-resistant S3-FIFO row cache with flat open-addressed lookup table | `rust_error` |
| `rust_primitives` | 1 | `rust_safetensors` | `crates/piper-loader-core/src/safetensors.rs` | Handle-free .safetensors parsing, bounds/depth/symlink checks, FileFingerprint, and TensorSlice algebra | `rust_error` |
| `rust_primitives` | 1 | `rust_ticket_ring` | `crates/piper-loader-core/src/ticket_ring.rs` | Monotonic lock-free GPU completion TicketRing tracking in-flight async DMA lifetimes | `rust_error`, `rust_gpu_ffi` |

## Enforced Structural Ceilings

Ratcheted bounds in `architecture.toml` `[metrics]` (run `uv run --no-sync python tools/check_architecture.py --report` for the X-Ray):

| Guardrail | CI Ceiling |
|---|---:|
| Component / Python-module / Rust-submodule import cycles | 0 |
| Components (`max_components`) | 26 |
| Reduced diagram arrows (`max_diagram_edges`) | 35 |
| Max unified import chain depth | 16 |
| Max Python behavioral inheritance depth | 1 |
| Max production file LOC (new files) | 900 |

## Seams & Structural Debt Tracker

- **Registered `Protocol`/`ABC` seams (0):** none
- **Grandfathered files > 900 LOC (14):** `crates/piper-loader-core/src/async_page_io.rs` (1050), `crates/piper-loader-core/src/direct_io.rs` (1350), `crates/piper-loader-core/src/gpu_ffi.rs` (1550), `crates/piper-loader-core/src/host_store/mailbox_stager.rs` (1700), `crates/piper-loader-core/src/host_store/mailbox_stager/worker.rs` (1050), `crates/piper-loader-core/src/host_store/mod.rs` (1950), `crates/piper-loader-core/src/host_store/ram_cache.rs` (2400), `crates/piper-loader-core/src/row_store.rs` (1050), `crates/piper-loader-core/src/safetensors.rs` (2200), `src/piper_loader/_blocks.py` (1350), `src/piper_loader/_slices.py` (1500), `src/piper_loader/_tables.py` (1300), `src/piper_loader/checkpoint.py` (1100), `src/piper_loader/model_loader.py` (1200)
- **Pass-through callables (0):** none
