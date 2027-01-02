# Changelog

All notable changes to Piper Loader are documented here.

## [Unreleased]

## [0.3.1] - 2027-01-02

### Changed

- **Require `piper-kernels>=0.15.0,<0.16`:**
  - Updated the `piper-kernels` dependency pin from `>=0.14.2,<0.15` to
    `>=0.15.0,<0.16` and refreshed `uv.lock` for compatibility with
    `piper-kernels` v0.15.0.
- **Simplify Loader State Machines, Rust Core, and Python Staging Engines
  (#151, #152, #153):**
  - Consolidated `RamCache` onto unified priority buckets (`0..=8`), flat
    bin-packing, O(1) rolling prefetch tracking, single-path unpublished-span
    admission, and direct scatter reads into unpublished spans on worker misses;
    eliminated double-copying on `FileTensor.read_cpu()` and non-64B row table
    staging.
  - Simplified `HostStateMap` pageable storage to `HashMap<usize, Arc<[u8]>>`
    (making `StateChunk` pinned-only with single-lock `commit_exchange`),
    simplified `TicketRing` / `PyEntryGuard` pending-ticket tracking, replaced
    21 hand-written CUDA/HIP symbol loads with `define_gpu_symbols!`, and
    replaced `MailboxStager` spin-polling with unified state/layout helpers.
  - Unified Python engine lifecycle scopes (`with_finish_scope`, `run_unload`),
    stream/capture/destination guards, CPU-fake `MailboxHandle` simulation,
    `TableLoader` sessions, `WaveStreams` copy-wave launch, and `BlockStreamPool`
    pre-indexed adapter/transcode plans while keeping the public Python API
    unchanged.

### Fixed

- **FFI Safety, DMA Lifecycles, ROCm/HIP Streaming, and Graph Capture Guards
  (#151, #152, #153):**
  - Centralized raw-pointer bounds/alignment validation (`validate_host_range`)
    and pairwise disjointness/uninit handling across Rust FFI entrypoints, and
    hardened leak-over-UAF teardown across `CachedSpan`, `StateChunk`,
    `MailboxStager`, and `PyEntryGuard` so failed syncs or active leases never
    deadlock or free in-flight buffers.
  - Fixed ROCm/HIP `WaveStreams` stream handling and sticky `hipErrorNotReady`
    queries, guarded `ModelLoader`, `StateCache`, and `CollectiveGroup`
    mutations against active CUDA/HIP Graph capture, prevented `GeneratorExit`
    error masking across stream scopes, and eliminated captured segmented-fetch
    control-tensor and tag leaks.

## [0.3.0] - 2027-01-01

### Added

- **Background Disk-to-RAM Block Prefetching & Non-Blocking Eager Lookahead
  (#148, #150):**
  - Added a GPU-API-free background `Prefetcher` inside `HostStore` that reads
    upcoming Disk-tier entries directly into pre-allocated 4 KiB-aligned
    `RamCache` chunks in `<= 16 MiB` cancellable chunks, with per-owner
    round-robin multi-GPU queues, foreground in-flight joining/queue stripping,
    and RAII drain barriers across step-boundary mutations (Closes #146).
  - Wired `offload_blocks` into `RamCache`'s strided `Pinned` / `Pageable` /
    `Disk` tier planner with Rust-owned rolling prefetch capacity and per-entry
    packing (`HostStore::prefetch_entries`), scanning ahead past VRAM-resident,
    GPU-buffered, and RAM-cached blocks.
  - Gated eager GPU `BlockBuffer` prefetch lookahead on atomic
    `transfer_batch_to_gpu(..., pinned_only=True)` transfers with clean
    pre-/post-copy TOCTOU rollback and buffered-hit self-eviction protection,
    eliminating synchronous disk/NFS and pageable H2D stalls before yielding
    the active block while preserving CUDA/HIP Graph capture paths (Closes #149).
- **Compact Ghost FIFO in `S3FifoRowCache` (#144):**
  - Added a zero-unsafe, O(1) 4-way set-associative Ghost FIFO (~3 B/row) and
    shifted the Small/Main split to 10%/90% so recurring working sets larger
    than Small promote straight into Main without thrashing, while omitting
    Ghost metadata on full-table caches.

### Changed

- **Breaking (Decouple `StateCache` Host Slabs from `HostStore` — #140):**
  - `StateCache.__init__` drops the `store: HostStore` parameter and accepts
    optional `runtime`, `max_pinned_bytes`, and `max_pageable_bytes` directly,
    exposing read-only `pinned_ram_bytes` and `pageable_ram_bytes` properties
    backed by independent `HostStateMap` pinned and pageable slabs.
  - Removed `state_used_bytes` and `num_state_entries` from `HostStoreStats`.
- **Breaking (Remove Legacy `HostStore` IO Buffer Parameters — #139):**
  - Removed `num_io_buffers` and `io_buffer_bytes` from `HostStore.__init__`
    and `io_buffer_reserved_bytes` from `HostStoreStats`, deleting legacy
    `HostPrefetch`, `IoBufferRing`, and `transfer_region_to_gpu`.
- **Require `piper-kernels>=0.14.2,<0.15` & Lock-Free `HostMailbox` Fault
  Trailer (#145):**
  - Updated the `piper-kernels` dependency pin to `>=0.14.2,<0.15`, wired the
    64-byte GPU→CPU `HostMailbox` fault trailer (`ring[off_fault]`) lock-free
    across `MailboxStager` / `MailboxHandle`, and collapsed `MailboxStager`
    locking to a single leaf mutex plus `OnceLock` cells.
- **2-Ring NVMe/PCIe Pipelining & Unified Staging (#138, #139, #141, #143,
  #147):**
  - Collapsed `async_page_io` into a unified `direct_io` engine with a lazy
    2-ring `io_uring` pool (`IORING_SETUP_COOP_TASKRUN`) and coalesce-first,
    strictly disjoint 4 KiB read planning with smart gap bridging (Fixes #136,
    #137).
  - Unified `MailboxStager` weight targets into CSR `WeightSlabs`, packed
    streaming `BlockBuffer` raw weights into a single 64B-aligned slab,
    pipelined NVMe and PCIe across 2-ring `HostMailbox` offload paths, routed
    eager `offload_blocks` through `HostStore.transfer_batch_to_gpu` (keeping a
    single-ring `HostMailbox` strictly for captured graphs), and capped
    `read_partial_admits` at 64 MiB per doorbell.

### Fixed

- **Eliminate `RamCache` Eviction & `S3FifoRowCache` Allocation Stalls (#145):**
  - Fixed `RamCache` worker stalls under large pinned+pageable budgets (#142)
    by reclaiming cooled non-target entries in `set_tier_groups`, adding O(1)
    per-tier `frequency_bytes` gating and `Chunk::max_free_run` tracking, and
    replacing per-victim chunk sorting with incremental `BTreeMap` interval
    coalescing.
  - Switched `S3FifoRowCache` backing arrays to fallible demand-zero
    `alloc_zeroed` allocation to avoid multi-second single-threaded `memset`
    stalls on large table caches and post-unload reloads.

## [0.2.6] - 2026-12-31

### Changed

- **Require `piper-kernels>=0.14.0,<0.15`:**
  - Updated the `piper-kernels` dependency pin from `>=0.13.0,<0.14` to
    `>=0.14.0,<0.15` and refreshed `uv.lock` for compatibility with
    `piper-kernels` v0.14.0.
- **Stride offloaded slices across VRAM, host RAM, and disk (#135):**
  - Added Step-1 (`frequency <= 1`) strided `Pinned` / `Pageable` / `Disk` tier
    planning in `HostStore` across active owners and `StateCache` claims while
    preserving adaptive frequency caching for `frequency >= 2`.
  - Distributed initial `SliceLoader` VRAM resident slots evenly across layers
    via exact integer telescoping when `resident_slices` is unset, and extended
    `prefetch_slices()` to overlap Wave 0 transfers behind intervening compute
    on CUDA `copy_stream` and single-stream async `HostMailbox` (ROCm/HIP and
    `meta`).

## [0.2.5] - 2026-12-30

### Changed

- **Adopt `piper-kernels>=0.13.0,<0.14` polymorphic `QuantizedWeight.transcode(out=...)` (#134):**
  - Updated `transcode_staged_on_stream` from the removed `transcode_into(target)` method to
    `transcode(out=target)`, bumped the `piper-kernels` dependency pin to `>=0.13.0,<0.14`,
    and added end-to-end `QuantizedWeightSpec` / `ModelLoader` coverage for `Mxfp4Tensor`,
    `Mxfp8Tensor`, `Fp8Tensor` (including misaligned tiled `GatherSlotSpan`, Qwen 4 / Mistral
    merges, and dense `active_type=torch.Tensor` GPU transcoding), and dense ConvRot
    transcoding.

## [0.2.4] - 2026-12-30

### Changed

- **Require `piper-kernels>=0.12.0,<0.13` (#133):**
  - Updated the `piper-kernels` dependency pin from `>=0.11.1,<0.12` to
    `>=0.12.0,<0.13` and refreshed `uv.lock` for compatibility with
    `piper-kernels` v0.12.0.

## [0.2.3] - 2026-12-28

### Added

- **`prefetch_slices()` for Overlapped Offloaded MoE Expert Fetches (#126, #128):**
  - Added `prefetch_slices(module, loader, ids, *, promote=True)` context
    manager yielding a one-shot `take_slices()` callable that overlaps
    offloaded decode expert fetches behind intervening GPU compute (CUDA:
    background copy stream overlapping both host prep and PCIe H2D copy;
    ROCm/HIP & `meta`: single-stream non-blocking `HostMailbox` submit/complete
    to avoid RDNA4 HIP Graph MEC stalls), with CUDA/HIP Graph capture support,
    zero extra VRAM, clean wave/resident fallbacks, and deterministic cleanup on
    unconsumed or exception exit.

### Changed

- **Overlapped Cold Block Prefetch & Unified GPU Batch Transfer (#131, #132):**
  - Added a compile-time GPU-API-free `HostPrefetch` host read-ahead producer
    (`HostStore::start_host_prefetch` / `transfer_batch_to_gpu_with_prefetch`)
    that streams cold disk and non-pinned entries in bounded
    `<= io_buffer_bytes` chunks behind active-block GPU compute while keeping
    all GPU APIs, `copy_stream`, 2-state `BlockBuffer`, `EntryGuard`, and
    CUDA/HIP Graph capture strictly on the main thread (warm all-pinned
    prefetches stay inline with zero threads spawned).
  - Unified `transfer_batch_to_gpu` and `transfer_region_to_gpu` onto one
    shared `run_gpu_targets` executor that packs consecutive small non-pinned
    entries into coalesced `IoBufferRing` scatter reads and shared `TicketRing`
    stamps, with Tier-1 leak-over-UAF hardening on fallback stream-sync failure.
- **Zero-Copy Coherent Mapped Pinned Chunks on AMD ROCm/HIP (#129, #130):**
  - Moved GPU-pinned chunk allocation behind `GpuRuntime::allocate_pinned_host()`
    (`PinnedHostRegion`), keeping `host_memory::AlignedRegion` pure OS memory
    and encapsulating CUDA (`mmap` + 2 MiB THP + `cudaHostRegister`) vs. HIP
    (`hipHostMalloc(..., Portable | Mapped | Coherent)`, page-aligned and
    zero-initialized with fallback to OS allocation + `hipHostRegister(Portable)`)
    privately inside `DynamicGpuRuntime`.
  - Eliminates `HostMailbox`'s per-miss CPU bounce copy on AMD ROCm for
    `SliceLoader`, `StateCache` (zero-copy H2D + direct D2H), and `BlockLoader`
    (`28`-layer `3×4 MB` RX 9070 XT `stage_only` drops from `21.98 ms` to
    `12.83 ms`, **1.71× faster**).
- **Unified Single `HostMailbox` per `SliceLoader` (#128):**
  - Removed `SliceLoader`'s redundant second `copy_mailbox`, sharing one
    `HostMailbox` across decode, prefetch, and wave streaming (cutting 1
    background mailbox worker thread per slice pool, reducing bounce RAM and
    `min_vram_bytes`, and serializing alternating eager CUDA streams cleanly).

### Fixed

- **Resident Fallback for Unregistered Submodules in `stream_slices()` (#127):**
  - `stream_slices(module, loader, ids)` now yields live parameters/buffers for
    submodules belonging to `loader.model` that are disjoint from
    `offload_slices` (e.g., resident modules or experts staged inside an active
    `offload_blocks` block during calibration), matching `use_block()` and
    `stream_rows()` while still rejecting foreign modules, ancestors or
    descendants overlapping `offload_slices`, and concrete `ids` against `meta`
    weights.

## [0.2.2] - 2026-12-25

### Added

- **Single-Stream Non-Blocking `prefetch_rows()` for `offload_tables` (#120):**
  - Added `prefetch_rows(table, loader, ids)` context manager yielding a
    one-shot `take_rows()` callable that submits a non-blocking single-stream
    `HostMailbox` doorbell on `__enter__` (via `piper-kernels>=0.11.1`'s
    `cache_exchange_slabs_(..., non_blocking=True)`) and completes into an
    owned tensor on `take_rows()`, enabling caller-scheduled CPU/NVMe overlap
    (e.g., Qwen4 Layer-1 PLE behind Layer 0) inside strictly single-stream
    CUDA/HIP Graphs with zero side streams and deterministic cleanup on
    unconsumed or exception exit.

### Changed

- **Single-Stream `TableLoader` & Zero-Alloc `RowStore` Decode Path (#120):**
  - Replaced `TableLoader`'s 2-stream `StreamPair` (`copy_stream`), cross-stream
    events, and 2-buffer ping-pong staging with strictly single-stream
    non-blocking submit/complete pipelining over 1 staging buffer per
    `(layout_key, batch_rows)` shape, eliminating AMD RDNA4 multi-stream
    HIP-Graph MEC contention and halving repeated-shape staging VRAM.
  - Eliminated steady-state decode heap allocations in `RowStore` and the
    `MailboxStager` `RowTable` worker (stack open-addressed deduplication up to
    128 rows, stack table-batch/field-span validation, reusable field-offset
    scratch) and raised `MailboxStager`'s active idle-spin window to 20 ms to
    avoid per-step OS wakeup latency across decode steps.
  - Bumped `piper-kernels` dependency floor to `>=0.11.1,<0.12`.
- **Breaking (Always-Offloaded `offload_tables`):**
  - `ModelLoader(offload_tables=...)` now keeps configured tables permanently
    offloaded to `RowStore` (`S3FifoRowCache` / Direct NVMe) + `HostMailbox`
    regardless of `max_vram_bytes` (including `max_vram_bytes=None`), rather
    than promoting them into VRAM when spare budget is available. Omit tables
    from `offload_tables` to keep them resident in VRAM (`stream_rows()` and
    `lookup_rows()` continue to work identically on resident modules).
  - `ModelLoader.full_vram_bytes` now excludes `offload_tables` row storage
    (counting only fixed quantized shared metadata), and live
    `load(max_vram_bytes=...)` resizes leave the table `HostMailbox` untouched.
  - Removed the redundant `num_resident_tables` and `num_streamed_tables`
    fields from `TableStats`.

### Fixed

- **Fail-Fast `meta` Table Guard (#122):**
  - `lookup_rows()`, `stream_rows()`, and `prefetch_rows()` now raise
    `RuntimeError` when evaluating a `meta` table weight (including forgotten
    `loader=None` on `offload_tables` or `ModelLoader(..., device="meta")`)
    with concrete CPU/GPU `ids`, instead of silently returning a `meta`
    tensor. Pure `meta` dry-runs (`meta` weight + `meta` `ids`) continue to
    work.

## [0.2.1] - 2026-12-23

### Changed

- **Offloaded Table (`offload_tables` / PLE) `HostMailbox` Scaling & Multi-Table
  Batching (#118):**
  - Replaced the fixed 64-entry `TableLoader` `HostMailbox` cap with
    byte-budgeted sizing up to 2048 entries (~16 MiB bounce RAM budget),
    restoring prompt-wide token deduplication and high-QD `io_uring`/IOCP
    batching on large prefills.
  - Generalized `RowStore` and `MailboxStager` `RowTable` targets to gather
    multi-table batches in a single deduplicated `AsyncPageReader` burst and
    single S3-FIFO cache lock per group, with reusable `RowTableScratch`
    buffers in the mailbox worker.
  - Replaced per-layer table staging with 3× geometrically ramped 1-ahead
    batches (`1, 3, 9, 27, ...`, e.g. `[1, 3, 9, 17]` for 30-layer decode),
    keeping layer-0 TTFT minimal while hiding cold NVMe I/O behind compute
    and keeping multi-stream CUDA/HIP Graph overlap active.
  - Reused `num_operations` tensors across table fetches and skipped redundant
    GPU bounds-check ops when eager CPU IDs are already validated.

## [0.2.0] - 2026-12-23

### Added

- **Offloaded `StateCache` Small-Entry Performance & 2048-Item `HostMailbox`
  (#115, #116, #117):**
  - Packed fixed-size `HostStateMap` entries into coarse ~1 MiB `RamCache`
    state slabs with O(1) slot allocation/recycling, step-boundary sparse
    compaction, per-slab write caching, zero-allocation `ExclusiveState`
    worker staging, and a 2 ms adaptive busy-wait worker spin window.
  - Raised `HostMailbox` capacity from 256 to 2048 items with byte-capped
    mailbox sizing (~20 MiB/direction coherent bounce budget), adopting the
    64B-aligned `promoted_flags` (`uint8[max_items]`) wire ABI and lazy
    `ExclusiveState`-only flag reads from `piper-kernels==0.11.0`.
  - Added optional `entry_offset` / `num_entries` scoping to `StateCache.put()`
    and `StateCache.fetch()`, pre-allocated reusable `[max_active]` plan
    buffers with `max_ops=max_active` capping and `SymInt`-safe `slice_len`
    bounds, and disabled degenerate 0-resident offload when
    `max_active >= max_entries`.
- **Cross-Language Vocabulary Enforcement (#112, #114):** Added
  `vocabulary/verbs.toml` and `vocabulary/terms.toml` dictionaries with CI
  enforcement via `tools/check_vocabulary.py`.

### Changed

- **Breaking (Codebase-Wide Vocabulary Standardization — #113, #114):** Completed the
  one-time naming standardization across Rust core, PyO3 FFI, and Python,
  retiring all legacy synonym verbs, non-verb-leading functions, and
  non-universal abbreviations in `vocabulary/verbs.toml` and
  `vocabulary/terms.toml` to zero:
  - `GpuRuntime`: renamed `auto()` / `cuda()` / `hip()` / `fake()` →
    `create_auto()` / `create_cuda()` / `create_hip()` / `create_fake()`,
    `alloc_mapped_host()` → `allocate_mapped_host()`, `device_synchronize()` →
    `synchronize_device()`, `device_can_access_peer()` → `can_access_peer()`,
    and `device_enable_peer_access()` → `enable_peer_access()`.
  - `MappedHostBuffer`: renamed `host_ptr` → `host_pointer` and `device_ptr()`
    → `get_device_pointer()`.
  - `CollectiveGroup`: renamed `mailbox()` → `get_mailbox()`, `poisoned_ranks()`
    → `read_poisoned_ranks()`, `warmup(ops=...)` → `warmup(operations=...)`,
    and `__init__(..., timeout_ns=...)` → `timeout_nanoseconds=...`.
  - `ModelLoader` / `StateCache` / `SafetensorsIndex` / `TableStats` / helpers:
    renamed `ModelLoader.param_names` → `parameter_names`,
    `StateCache.entry_bytes_for()` → `compute_entry_bytes()`,
    `default_ram_budgets()` → `resolve_default_ram_budgets()`,
    `resolve_path_strength(param_name, ...)` → `parameter_name`,
    `TableStats.io_ops` / `deduped_rows` → `io_operations` /
    `deduplicated_rows`, and converted `SafetensorsIndex.metadata()` /
    `shard_metadata()` into read-only properties.
  - Standardized internal Rust and Python identifiers (eliminating
    non-universal abbreviations like `ptr`, `op`/`ops`, `buf`, `dst`, `src`,
    `off`, `idx`, `len`, `fp`, `item`, `seq`, `param`, `dev`, `dir`, `err`,
    `exc`, `tb`, `mb`, `mem`, `mod`, `pos`, `reg`, `rel`, `res`, `val`, `cap`,
    `ctx`, `dedup`), collapsed verb synonyms (`alloc`→`allocate`,
    `begin`→`start`, `check`→`validate`/`require`, `cleanup`→`clear`/`release`,
    `ensure`→`require`/`prepare`, `make`→`build`, `setup`→`prepare`/`open`/
    `allocate`, `sync`→`synchronize`), and disambiguated `bound` strictly for
    model parameter binding.
- **Dependency & Wire ABI Update (#117):** Bumped minimum `piper-kernels`
  dependency to `>=0.11.0,<0.12` (adopting 2048-item `HostMailbox`
  `promoted_flags`, `max_ops`, and `ExchangePlan`-only
  `cache_exchange_slabs_`), and tightened internal `MAILBOX_*` Rust constants
  and layout helpers to module-private visibility.

## [0.2.0rc11] - 2026-12-21

### Added

- **Mixed-Bitrate Tier Rebalancing (`ModelLoader.rebalance()` — #89, #111):**
  Added between-turn / idle `ModelLoader.rebalance() -> bool` for mixed-bitrate
  `offload_slices` pools (e.g., variable-row Trellis MoE experts), ranking
  cross-tier VRAM slot shifts by expected PCIe miss bytes saved per VRAM byte
  across full-tier scratch-shrink regimes with exact 2-tier linear optimization,
  dual hysteresis gating (zero reallocation and preserved CUDA/HIP Graphs on
  single-tier, all-VRAM, or already-balanced pools), `SlotDirectory.copy_scores_from_`
  EWMA score continuity, active `max_vram_bytes` tracking across blocks/tables/slices,
  and deterministic OOM cleanup. Also fixed initial tier VRAM splitting in
  `fit_tier_surplus()` to weight by remaining VRAM demand rather than expert count.
- **Per-ID `StateCache` Reclamation & Standalone Sizing (#98, #105):** Added
  `StateCache.delete(ids)` for step-boundary reclamation of recycled entry IDs
  and standalone `StateCache.entry_bytes_for(entry_fields)`.

### Changed

- **Breaking (Unified `HostStore`, `HostMailbox` Transport, and Exclusive
  `StateCache` — #88, #90):** Replaced `WeightStore`, `GraphStager`
  (`launchHostFunc`), and inclusive `StateCache` with a single unified
  `HostStore` + GPU-driven `HostMailbox` architecture (zero legacy shims):
  - Renamed `WeightStore` / `WeightStoreStats` → `HostStore` / `HostStoreStats`
    (with `state_used_bytes` and `num_state_entries`) and extended `RamCache`
    with mutable, non-discardable `EntryBacking::State` sharing the
    `pinned <-> pageable` `ChunkArena` and frequency-gated LRU (`freq: 0..=7`)
    with read-only weights (discardable weights always evict before live state;
    live state demotes `pinned -> pageable` losslessly and never silently drops).
  - Replaced `GraphStager` (`cudaLaunchHostFunc` / `hipLaunchHostFunc`) and
    `GpuRuntime.supports_host_func` with Rust `MailboxStager` over
    `piper_kernels.cache.HostMailbox` + `cache_exchange_slabs_` across all four
    GPU consumers (`offload_slices`, `offload_blocks`, `offload_tables`,
    `StateCache`), enabling zero-copy UVA mapped pinned host pointers on CUDA
    with coherent bounce fallback on HIP/non-UVA, single-stream ownership, and
    zero CPU wakeups on GPU hits or empty ops.
  - Rewrote `StateCache` as an **exclusive** cache over `HostStore` +
    `SlotDirectory(policy="s3_fifo")` + `HostMailbox`: VRAM-resident entries
    consume 0 host RAM, promotions delete the host copy via `promoted_mask`,
    and `unload(preserve=True)` streams only occupied entries in bounded chunks
    into cooled `HostStore` entries (~1× peak host RAM).
  - Removed legacy `ModelLoader.reset_scores()` and legacy per-step
    `ModelLoader.rebalance()` (replaced by real between-turn tier rebalancing
    above).
- **Breaking (Public API Cleanup & Naming Alignment — #106–#110):**
  - Refactored `StateCache(entry_fields, *, max_entries, store, ...)` and
    `StateCache.entry_bytes_for(entry_fields)` to take per-entry field shapes
    plus explicit `max_entries` (allowing 0-D scalar fields and enforcing
    `1 <= max_entries <= i32::MAX` in both Python and Rust `HostStateMap`).
  - Renamed `FileSlice` → `FileTensor`, `QuantizedSpec` → `QuantizedWeightSpec`
    (`weight_type`), `prepare_quantized_export` → `unfold_quantized_checkpoint`,
    `ModelLoader.adapter_epoch` → `adapter_version`, and aligned naming across
    Rust core, PyO3 FFI, and Python (`entry`/`slot`/`buffer`/`chunk`/`slab`/
    `segment`, `num_*`/`max_*`/`*_bytes`/`*_ptr`/`is_*`, `ModelLoader.param_names`,
    `GpuRuntime.is_stream_complete()`).
  - Unified `ModelLoader.load(max_vram_bytes=...)` for in-place live VRAM
    resizing, added `StateCache.close()` / `is_closed`, and aligned context
    manager `__exit__()` across `ModelLoader`, `StateCache`, and `CollectiveGroup`.
- **Architecture, Packaging, & CI Hardening (#91–#104):** Split pure-Rust
  `piper-loader-core` from the PyO3 FFI crate, decomposed Rust and Python
  monoliths under an enforced 800-LOC zero-debt unified DAG, enabled strict
  Pyright and Rust MSRV 1.95 checks, unified local/CI checks under
  `tools/check.py`, and bumped minimum `piper-kernels` dependency to
  `>=0.10.1,<0.11`.

## [0.2.0rc10] - 2026-12-18

### Changed

- **Rust RAII Teardown & Python Source Hygiene:** Eliminated `weakref`,
  Python `__del__` finalizers, `object.__setattr__`, module-global mutable
  registries/counters, and `@dataclass(slots=True)` across `src/piper_loader/`
  (enforced by AST architecture tests):
  - Removed `torch.compile(fullgraph=True)` custom-op tracing
    (`piper_loader::stage_slices_`) and its global `_ACTIVE_POOLS`
    `WeakValueDictionary` from `stream_slices()`; compiled inner kernels
    (`torch.compile(moe_ffn, fullgraph=True)`), `stream_blocks()`, `StateCache`,
    and monolithic CUDA/HIP Graph capture/replay remain supported.
  - Replaced `CollectiveGroup.__del__` / `_RETAINED_UNSAFE_BUFFERS` and
    `ModelLoader.__del__` / `gc_close()` with Rust RAII guards
    (`DeviceSyncGuard`, `WeightGuard`) that synchronize devices/DMA tickets on
    `Drop` and leak buffers rather than risking GPU UAF on sync failure.
  - Replaced `_ADAPTER_UID_COUNTER` hashing with exact active-plan signatures
    and an instance-local monotonic `ModelLoader.adapter_epoch`, and removed
    `object.__setattr__` from `FileSlice` and `QuantizedSpec`.

- **Breaking (`WeightStore` & `ModelLoader` RAM Cache Policy):** Replaced
  `WeightStore`'s 2-hit scan-resistant LRU + manual `cache_in_ram` toggles with
  a unified frequency-gated LRU (`freq: 0..=7`, periodic halving) and implicit
  resident/unload cooling (#84):
  - Removed `cache_in_ram` from `ModelLoader.load()`, `set_vram_bytes()`,
    `rebalance()`, `set_adapters()`, `stream_blocks()`, `use_block()`, and
    internal `WeightStore` transfer APIs.
  - `ModelLoader` automatically cools VRAM-resident weights right after loading
    and cools all model weights on `unload()`, allowing resident copies to stay
    warm in RAM when headroom exists while yielding on Step 1 under pressure
    (fitting `VRAM + RAM` combined capacity and enabling Step-1 model switches
    with `pinned -> pageable` demotion).
  - Cyclic dense loops larger than `pinned` or total RAM no longer thrash
    `pinned <-> pageable` or `RAM <-> Disk`, while hot weights (`incoming >=
    victim + 2`) promote cleanly into pinned RAM with lossless `pinned <->
    pageable` swap.
  - `GraphStager` Host-Node callbacks (`stream_slices`, captured `stream_blocks`)
    now update frequency counters and admit qualifying misses (including chunked
    `> 4 MiB` weights) into pre-reserved pinned slabs or pageable RAM with zero
    GPU API calls; `ModelLoader.load()` and `set_vram_bytes()` automatically
    pre-grow pinned slabs when offloaded blocks or slices exist.
  - Raised default `WeightStore(..., chunk_bytes=...)` from 64 MiB to 256 MiB
    and updated Linux `default_ram_budgets()` from 70% pinned / 10% pageable to
    80% pinned / 0% pageable (Windows remains 45% pinned / 30% pageable).

## [0.2.0rc9] - 2026-12-17

### Changed

- Parameterized `ModelLoader[M: nn.Module = nn.Module]` generically over its
  bound module type and exposed `ModelLoader.model -> M` as a read-only
  property (covariant in `M`, so `ModelLoader[SubModule]` stays assignable to
  bare `ModelLoader` and all streaming helpers).

## [0.2.0rc8] - 2026-12-17

### Changed

- **Breaking (Storage & Loader Naming Alignment):** Standardized public and
  internal storage vocabulary around one meaning per term (`entry`, `slot`,
  `buffer`, `chunk`, CPU `pinned` vs. GPU `resident`, and `num_*` object counts):
  - **`WeightStore`** (formerly `HostStore`): renamed `HostStore` →
    `WeightStore`, `HostStoreStats` → `WeightStoreStats`, `default_host_budgets`
    → `default_ram_budgets`, `slab_bytes` → `chunk_bytes`, `bounce_slots` →
    `num_io_buffers`, `bounce_slot_bytes` → `io_buffer_bytes`,
    `bounce_bytes` → `io_buffer_reserved_bytes`, and `pinned_entries` /
    `pageable_entries` → `num_pinned_entries` / `num_pageable_entries`.
  - **`StateCache`** (formerly `PageCache`): renamed `PageCache` → `StateCache`,
    `PageStaging` (`slab`) → `StateBuffer` (`buffer`), `allocate_staging(num_pages=...)`
    → `allocate_buffer(num_entries=...)`, `max_pages` → `max_entries`,
    `record_stride` → `entry_bytes`, `host_bytes` → `ram_bytes`, and
    `fetch(ids)` / `put(ids, ...)`.
  - **`ModelLoader`:** renamed `host=` → `store=`, `offload=` →
    `offload_blocks=`, `streaming_slots_per_layout=` → `num_block_buffers=`,
    `max_active=` → `max_active_slices=`, `pinned_slices=` → `resident_slices=`,
    `pinned_block_count` / `streamed_block_count` → `num_resident_blocks` /
    `num_streamed_blocks`, `stats` (`ModelLoaderStats`) → `block_stats`
    (`BlockStats`), `stream(..., next=...)` / `use()` →
    `stream_blocks(..., prefetch=...)` / `use_block()`, removed redundant
    `resident_bytes` (use `min_vram_bytes` / `full_vram_bytes` / `vram_bytes`),
    and renamed `TableStats` `pinned_tables` / `streamed_tables` / `open_files`
    / `cache_capacity_rows` / `cache_cached_rows` → `num_resident_tables` /
    `num_streamed_tables` / `num_open_files` / `max_cached_rows` /
    `num_cached_rows`.
  - **Internal modules:** aligned Rust (`weight_store/`, `chunk_arena.rs`,
    `io_ring.rs`, `row_store.rs`) and Python (`weight_store.py`, `state_cache.py`,
    `_quantized.py`, `_blocks.py`, `_slices.py`, `_tables.py`, strict leading `_`
    on internal helpers/classes).
- **Breaking (`TicketRing` / `WeightStore` / `ModelLoader`):** Moved per-device
  `TicketRing` ownership inside Rust `WeightStore` (formerly `HostStore`),
  removed `TicketRing` and `tickets=` from the public Python API (`ModelLoader`,
  `WeightStore`, `_core`), and narrowed `WeightStore` to a pure resource-manager
  public API (`__init__`, `runtime`, `set_budgets`, `clear_idle`, `stats`) (#80, #81):
  - `WeightStore` lazily creates and retains one `TicketRing` per GPU device
    index for its lifetime so multiple loaders sharing a `WeightStore` reuse one
    monotonic event ring per GPU automatically without caller plumbing.
  - Low-level weight registration, CPU reads, and raw GPU DMA/ticket transfer
    methods (`register`, `register_cached`, `register_packed_record`,
    `unregister`, `read_cpu_tensor`, `read_cpu_region`, `transfer_batch_to_gpu`,
    `transfer_region_to_gpu`, `sync_ticket`) are now internal to `WeightStore`;
    `transfer_to_gpu` and Rust `read_cpu_bytes` / `sync_device` were removed.
  - `ModelLoader` tracks and drains only its own per-stream pending tickets on
    step-boundary quiesce and GC teardown instead of calling `sync_all()` across
    other loaders sharing the same GPU, and lazily creates CUDA streaming
    copy/host streams only when blocks or tables actually spill off-GPU.
  - Moved `PackedRecord` layout/overlap validation to a single registration
    boundary in Rust `WeightStore::register_weight()`, eliminated redundant
    staging/copy passes in `bytes_to_cpu_tensor` and `_read_cpu_tensor`, and
    batched quantized adapter GPU transfers.

## [0.2.0rc7] - 2026-12-16

### Changed

- **Breaking (`offload_tables` / `RowTable`):** Replaced standalone `RowTable`,
  `RowTableStats`, `GatherTicket`, and `ModelLoader.table(module)` with a
  unified internal `_TablePool` (`TablePool` in Rust + `GraphStager.stage_table`
  Host Nodes) and symmetric high-level helpers `stream_rows(tables, loader, ids)`,
  `lookup_rows(table, loader, ids)`, and `ModelLoader.table_stats -> TableStats | None`
  (#77):
  - All `offload_tables` share one `AsyncPageReader`, one deduplicated shard FD
    map, unified per-`row_bytes` `S3FifoRowCache` pools (proportional split across
    distinct `row_bytes` groups), and one shared `GraphStager` Host-Node engine
    driving both eager 1-ahead prefetch and monolithic CUDA/HIP Graph capture
    through a single 2-slot pinned bounce pair (zero per-table threads, `io_uring`
    rings, or duplicate pinned staging buffers).
  - `offload_tables` now participate in `ModelLoader`'s single `vram_bytes`
    budget (`load(vram_bytes=None)` pins tables GPU-resident; tighter budgets
    spill tables first before blocks and `offload_slices`; `set_vram_bytes()`
    transitions smoothly in both directions).
  - Offloaded dense and fixed-row quantized (`ConvRotInt8Tensor`, uniform
    `ConvRotTrellisTensor`) tables capture natively inside one monolithic
    CUDA/HIP Graph via `GraphStager` Host Nodes with 1-DMA H2D per captured shape
    and captured `dequantize()`, supporting dynamic GPU `ids` across replays
    without recapture.
- **Breaking (`PageCache`):** Changed `PageCache.unload(*, preserve: bool = False)` to free VRAM,
  pinned-host, and any previously saved CPU buffers with zero CPU allocation or copy by default
  (matching `ModelLoader.unload()`), while keeping opt-in pageable CPU preservation via
  `unload(preserve=True)` for seamless restore across `load()` calls, and removed redundant
  `PageCache.close()` / `PageCache.is_closed` (`__exit__` now calls `unload()`) (#74).
- Optimized live `PageCache.load(vram_bytes=...)` resizes to no-op when the layout is unchanged,
  reuse the existing pinned host slab across offloaded resizes, and transfer directly between VRAM
  and pinned host RAM across all-VRAM ↔ offloaded transitions without a 2× pageable CPU bounce
  (#74).

## [0.2.0rc6] - 2026-12-15

### Added

- Added unified slice offload to `ModelLoader` (`offload_slices`, `max_active`,
  `pinned_slices`, `rebalance()`, `reset_scores()`, and `stream_slices()`), backed by
  `HostStore` + `GraphStager` + `piper_kernels.cache.SlotDirectory` +
  `cache_scatter_slabs_` for 1-pass decode, double-buffered prefill waves, mixed-bitrate
  Trellis, `torch.compile(fullgraph=True)`, and unbroken CUDA/HIP Graphs over 4-tier
  VRAM → Pinned RAM → Pageable RAM → Direct NVMe storage (#64).
- Added `ModelLoader(offload_tables=..., table_cache_bytes=0)` and
  `ModelLoader.table(module) -> RowTable` (0-VRAM disk-backed row tables auto-excluded from
  enclosing `offload` blocks, with optional total S3-FIFO host RAM row cache budget split
  proportionally by table disk size, cleared on `unload()`, and closed on `close()`) (#64, #70).
- Added CUDA/HIP Graph capture support for offloaded `ModelLoader` (`stream()` / `use()`,
  including quantized transcode and online LoRA merges) backed by `GraphStager.stage_batch` so
  one captured graph replays across Pinned RAM, Pageable RAM, and Direct NVMe eviction without
  recapture (#64).
- Added `GpuRuntime.supports_host_func` (`cudaLaunchHostFunc` / `hipLaunchHostFunc` dynamic
  loader), lock-free slab pin/unpin outside `HostStore` cache locks, `HostStore::read_cpu_ranges`,
  and the internal `_core.GraphStager` CUDA/HIP Graph Host-Node ping-pong staging engine for
  4-tier `HostStore` offload (#64).
- Added `ModelLoader.close()` and `ModelLoader.is_closed`: `close()` unloads GPU buffers and
  unregisters private CPU `WeightBacking::Memory` weight IDs from `HostStore` without touching
  shared file-backed `register_cached()` entries; `WeightCache` and dense `RegisteredQuantized`
  also drop caller CPU tensor references immediately after `HostStore` registration (#62).
- Added zero-I/O `FileSlice.stack(slices, dim=0)`, 3-D `dim=0` `QuantizedSpec.cat()` and
  2-D → 3-D `QuantizedSpec.stack()`, and format-agnostic `cat_checkpoint_values()` /
  `stack_checkpoint_values()` helpers.
- Added automatic uniform → variable-row Trellis storage alignment in `WeightCache` so uniform
  routed experts and variable-row shared experts pack into one shared bank seamlessly.
- Added `GatherTicket.wait()`, zero-I/O `IndexedFileTensor.alloc_staging(n_rows)`,
  `IndexedFileTensor.materialize(staging, *, out=None)`, `IndexedFileTensor.gather(indices)`,
  `IndexedFileTensor.vram_bytes` (with lazy quantized `shared_dev` freed by `clear_idle()`/`close()`),
  and `device="meta"` support on `IndexedFileTensor`.

### Changed

- **Breaking (`Adapter`):** Replaced `Adapter.from_state_dict(...)` with direct
  `Adapter(deltas=None, *, values=None, allow_partial_targets=False, name="")` construction,
  separating additive `deltas` (LoRA pairs and full-rank non-quantized deltas) from complete
  parameter `values` (plain tensors, `FileSlice`, or `QuantizedSpec`) with order-independent
  composition (`values` materialized first, then additive `deltas` broadcast on top), arbitrary
  shape/dtype/quantized replacement on resident parameters with 1× VRAM lazy base allocation,
  in-place slot staging for matching-shape/dtype concrete offloaded weights, and truthful live
  `ModelLoader.vram_bytes` (#71).
- **Breaking (Unified `ModelLoader`):** Removed `WeightCache` (replaced by
  `ModelLoader(offload_slices=...)` + `stream_slices()` with zero private multi-GB pinned
  host slabs) and updated `PageCache` for `piper-kernels` inclusive-only `SlotCache` (#64).
- **Breaking (`RowTable`):** Renamed `IndexedFileTensor` / `IndexedFileTensorStats` (and module
  `indexed.py` / `indexed_io.rs`) to `RowTable` / `RowTableStats` (`row_table.py` / `row_table.rs`)
  to align with `ModelLoader(offload_tables=...)` and `ModelLoader.table(module)` (#64).
- Bumped minimum `piper-kernels` dependency to `>=0.10.0rc9,<0.11` (adopting host-less
  `SlotDirectory`, `cache_plan_fetch_`, `cache_plan_waves_`, `cache_build_wave_map_`, and
  `cache_scatter_slabs_`).

### Fixed

- Scaled `ModelLoader(offload_slices=...)` per-pool EWMA decay to `0.99 ** (1 / num_modules)`
  so cross-layer shared pools decay at ~0.99 per full forward pass without biasing later
  layers over earlier ones (#70).
- Clamped `RowTable` S3-FIFO row cache capacity to `total_rows` (using direct Main fill with
  zero cold-scan eviction when the full table fits in `cache_bytes`) and skipped host row
  cache, pinned staging, and ticket allocation on `device="meta"` (#70).

## [0.2.0rc5] - 2026-12-14

### Added

- Added zero-read `FileSlice.unbind(dim=0)` and multi-segment `FileSlice.cat(slices, dim=0)`
  (owned in Rust `TensorSlice` with adjacent-segment coalescing, zero CPU RAM copies, and direct
  bounce-ring/scatter streaming), plus zero-payload-I/O format-agnostic `QuantizedSpec` methods
  `unbind(dim=0)`, `cat(specs, dim=0)`, `align_storage_layout(target)`, `read_cpu(max_bytes=None)`,
  `to_meta()`, and `from_weight(weight, active_type=None)` so MoE and projection-fusing callers
  can slice, concatenate, and align weights on SSD bookmarks without importing format-specific
  `piper-kernels` weight subclasses (#60).

### Changed

- **Breaking (`FileSlice`):** Made `FileSlice` (and Rust `TensorSlice`) self-contained over
  unified `FileSegment` lists (`Arc<[FileSegment]>`), replacing `FileSlice.index` and
  `FileSlice.file_id` with `FileSlice.files -> tuple[Path, ...]` (the unique backing checkpoint
  file paths in segment order) so cross-file `cat()`/`narrow()` slices always report truthful
  file ownership, compare equal when canonicalized, and no longer keep their parent
  `SafetensorsIndex` alive.
- Bumped minimum `piper-kernels` dependency to `>=0.10.0rc7,<0.11` (adopting unified
  `StoragePlan`, `QuantizedWeight.cat_plan()`, and `QuantizedWeight.align_storage_layout_plan()`).

## [0.2.0rc4] - 2026-12-13

### Added

- `IndexedFileTensor` now accepts single or dim-0 sharded fixed-row `QuantizedSpec`s (such as
  uniform-bitrate `ConvRotTrellisTensor` and `ConvRotInt8Tensor`) format-agnostically via
  `QuantizedWeight.row_slice_plan()`, gathering all per-row storage slots through one unified
  multi-field Rust `io_uring`/IOCP/`S3FifoRowCache` engine with single-DMA H2D into contiguous
  packed `QuantizedWeight` outputs (including static `out=` reuse for split CUDA/HIP Graphs).
- Added `PageCache.close()` and `PageCache.is_closed`, matching `WeightCache` and
  `IndexedFileTensor` lifecycle conventions (and `PageCache.__exit__` now calls `close()`).
- Added `IndexedFileTensor.clear_idle()`, dropping cached rows in `S3FifoRowCache` (returning
  backing RAM to the allocator) and releasing idle pinned GPU staging buffers while keeping open
  shard descriptors and the async runner ready for subsequent gathers.

### Changed

- **Non-destructive `PageCache.unload()`:** `PageCache.unload()` now parks live pages into
  pageable (non-pinned) CPU RAM before freeing all VRAM and pinned host slabs, and subsequent
  `PageCache.load(vram_bytes=...)` restores parked pages transparently across all-VRAM and
  offloaded modes. `PageCache.reset()` now also works while unloaded to discard parked CPU pages.

### Removed

- **Breaking:** Removed `split_vram_budget()` and `Budgetable` from the public API; callers
  budget each `ModelLoader`, `WeightCache`, and `PageCache` directly via `vram_bytes=`.

## [0.2.0rc3] - 2026-12-13

### Added

- Added `cache_in_ram: bool = True` to `WeightCache.load()` and
  `HostStore.transfer_region_to_gpu()`, admitting bulk GPU region loads into `HostStore`
  pinned/pageable RAM (with pageable → pinned promotion) and unifying zero-copy pinned H2D
  DMA batching (`TicketRing` stamping without holding `HostStore`'s cache mutex across H2D
  DMA or `TicketRing::stamp`) across `transfer_to_gpu`, `transfer_batch_to_gpu`
  (`ModelLoader`), and `transfer_region_to_gpu` (`WeightCache`) so
  `WeightCache.unload()`/`load()` shares unified RAM LRU eviction with `ModelLoader`.

### Changed

- **Breaking (`HostStore` naming & layered Rust core):**
  - Standardized RAM tier terminology to `pinned` / `pageable` across `HostStore` config,
    `set_budgets()`, `HostStoreStats` (`max_pageable_bytes`, `pageable_used_bytes`,
    `pageable_reserved_bytes`, `pinned_entries`, `pageable_entries`, `pinned_hits`,
    `pageable_hits`), and Rust `HostStoreConfig`/`HostStoreStats`.
  - Aligned `HostStore` read/transfer verbs 1:1 across Python, PyO3 (`_core`), and Rust:
    `read_cpu_tensor`/`read_cpu_bytes`, `read_cpu_region` (formerly `populate_tensor` /
    `populate_host_buffer` / `populate_weights_into_slice`), `transfer_to_gpu` (formerly
    Python `transfer_to_tensor`), `transfer_batch_to_gpu` (formerly `transfer_batch`), and
    `transfer_region_to_gpu` (formerly `populate_gpu_tensor` / `transfer_gpu_region` /
    `transfer_weights_into_gpu_region`).
  - Split `crates/piper-loader-core/src/host_store.rs` into compiler-enforced modules
    (`host_store/{slab_arena, bounce_ring, ram_cache, mod, tests}.rs`) and unified
    `BounceRing`-vs-pageable staging fallback paths.

## [0.2.0rc2] - 2026-12-11

### Added

- `WeightCache` now packs fixed-shape N-D `variable_storage_slots` (such as uniform 2-D
  `ConvRotTrellisTensor` `[out, row_bytes]` `bitstreams` with omitted `row_offsets`) directly into
  the single 64B-aligned fixed slab with zero payload arenas and zero `slot_offsets` tables
  (1-DMA per expert), while keeping 1-D ragged variable-row payloads on `TieredSlab` arenas.
- Added `WeightCache` (read-only indexed weight bank for MoE experts, embeddings, and LoRAs,
  including multi-tier per-projection variable payload `TieredSlab`s with static `slot_offsets`,
  offloaded-only shared scratch sizing, optional 0%-padded resident-only `pinned_items`, and wave
  streaming via `plan_waves()`, `stage_wave(..., double_buffer=...)`,
  `iter_waves(..., double_buffer=...)`, and `clear_scratch()` for prefill and 2-stream ping-pong
  overlapped decode/MTP),
  `PageCache` + `PageStaging` (format- and attention-agnostic read/write fixed-size paged
  cache for Trellis KV, BF16/FP8 KV, or MLA latents), and `split_vram_budget()` (`Budgetable`
  protocol) to divide a VRAM budget uniformly across `ModelLoader`s, `WeightCache`s, and
  `PageCache`s. Both caches run on plain VRAM when within budget or GPU-driven
  `piper_kernels.cache.SlotCache` (`exclusive`+`ewma` for weights, `inclusive`+`s3_fifo` for
  pages) with zero host syncs and zero `if offloaded:` branching in models.
- Exposed `HostStore.populate_tensor` and `HostStore.populate_gpu_tensor` over Rust
  `IoPool`/`BounceRing` parallel scatter I/O for fast bulk weight-cache loading.
- `use(..., prefetch=...)` now accepts a sequence of `nn.Module`s (e.g.
  `list`/`tuple`) in addition to a single `nn.Module`, best-effort prefetching
  targets in order while protecting earlier targets in the same call from
  self-eviction (rejecting `nn.ModuleList` to avoid ambiguity with
  `stream(..., next=...)`).

### Changed

- **Breaking:** Restored `ModelLoader` to pure dense/DiT `nn.Module` loading (removed
  `slab_paths` / `slab_groups` / `slab_scratch_slots` / `slab_views()` / `slab_waves()` /
  `promote()` / `rebalance()` / `RebalanceResult`); pair `ModelLoader` with standalone
  `WeightCache`, `PageCache`, and `split_vram_budget()`.
- Bumped minimum `piper-kernels` dependency to `>=0.10.0rc6,<0.11`.
- `AlignedRegion` aligns `>= 2 MiB` Linux allocations to `2 MiB` with `MADV_HUGEPAGE`
  (accelerating `HostStore` Tier 2a slabs).
- **Breaking:** Accelerated `IndexedFileTensor` with coalesced 4–16 KiB `ReadOp` planning,
  zero-copy direct miss scatter (removing temporary `wave_buf` allocations, cross-chunk
  `try_global_dedup`, and per-worker `WorkerScratch` page caching), and a dedicated QD-128
  async page reader (`io_uring` with registered files/buffers on Linux, `FILE_FLAG_OVERLAPPED`
  + IOCP on Windows, `IoPool` fallback), exposing `io_ops` in `stats`.
  `IndexedFileTensor.index_select()` / `index_select_async()` now require CPU `indices`
  tensors (rejecting GPU tensors to prevent hidden GPU→CPU sync stalls).
- **Breaking:** Unified public naming across `HostStore` and `IndexedFileTensor`:
  renamed `HostStore(..., enable_direct_io=...)` (and Rust `HostStoreConfig::enable_direct_io`)
  to `direct_io`, and changed `IndexedFileTensor.stats()` (`dict[str, Any]` method) to a
  typed `IndexedFileTensor.stats` property returning a frozen `IndexedFileTensorStats`
  dataclass (matching `HostStore.stats -> HostStoreStats`).
- **Breaking:** Aligned `ModelLoader`, `WeightCache`, `PageCache`, `IndexedFileTensor`, and
  `split_vram_budget()` onto one uniform pre-1.0 contract:
  - `ModelLoader`: moved `streaming_slots_per_layout` to `__init__()` (so `min_vram_bytes` is
    always exact pre-load), renamed `total_bytes` -> `full_vram_bytes`,
    `is_all_resident` -> `is_offloaded`, `load(vram_budget=...) -> None` ->
    `load(vram_bytes=...) -> Self`, `set_vram_budget()` -> `set_vram_bytes()`, replaced
    `streamer_stats() -> dict[str, int]` with typed `stats -> ModelLoaderStats`, removed the
    redundant `vram_budget` property, and added context-manager support (`__enter__`/`__exit__`
    unloading on exit).
  - `PageCache`: moved GPU/host allocation out of `__init__()` into reversible
    `load(*, vram_bytes=None) -> Self` (deleting `PageCache.budget_bounds()` and making
    `unload()` reversible) and added context-manager support (`__enter__`/`__exit__` unloading
    on exit).
  - Strict `vram_bytes` upper-bound semantics across `ModelLoader`, `WeightCache`, `PageCache`,
    and `split_vram_budget()`: `vram_bytes=None` means full VRAM and any integer
    `< min_vram_bytes` (including `0` when `min_vram_bytes > 0`) raises `ValueError` (pass
    `min_vram_bytes` explicitly for minimum offloading).
  - Added `is_closed` to `WeightCache` and `IndexedFileTensor`, added `__enter__`/`__exit__`
    to `WeightCache` (closing on exit), and rejected entering already-closed `WeightCache` /
    `IndexedFileTensor` instances (matching `CollectiveGroup`).
  - Trimmed 6 half-exported internal plumbing symbols (`AdapterPlan`, `build_adapter_plan`,
    `RegisteredQuantized`, `allocate_quantized_buffers`, `register_quantized`,
    `register_quantized_tensor`) from top-level `piper_loader.__all__` (still available in
    `piper_loader.adapters` and `piper_loader.quantized`).
- **Breaking:** Tightened the public Python API to be self-contained and zero-`Any`:
  re-exported `MappedHostBuffer` and `WeightMapping` from top-level `piper_loader`, unified
  `Adapter.from_state_dict()`, `ModelLoader`, and `WeightCache` onto `CheckpointValue`
  (removing duplicate `AdapterValue`, `ModelWeightValue`, and `WeightCacheSource` aliases),
  hid direct `__init__()` behind `TypeError` on factory-only types (`Adapter`, `FileSlice`,
  `GatherTicket`, `GpuRuntime`, `SafetensorsIndex`), narrowed `QuantizedSpec` to
  `type[QuantizedWeight]` / `Mapping[str, object]` / `type[torch.Tensor]` (retiring legacy
  GGUF `default_active_type` probing), and aligned `CollectiveGroup.__enter__`/`__exit__`
  signatures with the other context managers.

### Removed

- **Breaking:** Removed legacy `SlabPool`, `SlotSchema`, `FieldSpec`, `SlabFieldSource`,
  `SlabViews`, `SlabWave`, `RebalanceResult`, Rust `piper-loader-core::{arena,slab_pool}`
  modules, `MappedHostBuffer.as_dlpack()` / `DlpackView` / `MappedHostLease`, and unused
  Rust `SlabPool` FFI hooks (`memcpy_d2d_async`, `memcpy_d2h_async`,
  `MappedHostBuffer::from_registered_region`, `AlignedRegion::register_mapped`,
  `HostStore::copy_slice_to_gpu`), deleting ~7,800 net lines superseded by `WeightCache`,
  `PageCache`, and `piper_kernels.cache`.

### Fixed

- Coalesce all close-size variable-length `WeightCache` offloaded tiers within per-projection
  `tier_tolerance` (default `0.15`, `0.0` for exact 64B grouping), split offloaded resident VRAM
  proportionally to tier size (eliminating small-tier starvation while keeping scratch-shrinking
  auto-pin for tiny oversized outliers), and register variable payload fields individually in
  `HostStore` so all-VRAM, uniform, and `tier_tolerance=0.0` tiers stay at `0%` padding.

## [0.2.0rc1] - 2026-12-05

### Added

- Unified dense-first single-budget coordination on `ModelLoader`: callers can
  now pass `slab_paths` (checkpoint key prefixes `<prefix>.<expert_idx>.<proj>`)
  or `slab_groups` + `slab_scratch_slots` directly to `ModelLoader` to auto-infer
  `SlotSchema`s and auto-bucket compatible layers (including mixed-bpw Trellis)
  into the minimum number of `SlabPool`s, managed under one `vram_budget` via
  `load()`, `set_vram_budget()`, `slab_views()`, `slab_waves()`, `promote()`,
  `rebalance() -> RebalanceResult` (zero-recapture intra-pool page flips plus
  optional cross-pool budget transfers), `unload()`, and `vram_bytes` /
  `SlabPool.{min,full}_vram_bytes()` / `SlabPool.is_idle`.
- Format-agnostic `piper_quantization` v3 checkpoint envelope, folding, and
  export helpers (`open_checkpoint()`, `fold_quantized_checkpoint()`,
  `encode_checkpoint_quantization()`, `decode_checkpoint_quantization()`, and
  `prepare_quantized_export()`): delegates per-weight JSON leaves to
  `piper-kernels`'s `encode_weight_metadata()` / `decode_weight_metadata()`,
  flattens/folds storage slots via `f"{key}.{slot}"` with zero payload disk I/O
  and strict shard-metadata consistency checks across single-file and sharded
  `.safetensors` checkpoints.
- Disk-backed batched and async `dim=0` row gather engine (`IndexedFileTensor`
  and `GatherTicket`): logically concatenates single or multi-shard
  `FileSlice`s (contiguous or dim-1 strided 2-D) without `mmap`, dispatches
  deduplicated/sorted parallel positional reads (`O_DIRECT`/`FADV_RANDOM` with
  intra-batch 4 KiB page reuse and buffered fallback) across a shared
  process-wide `IoPool`, provides an optional strictly RAM-bounded `O(1)`
  25/75 2-queue S3-FIFO row cache with a compact flat `Vec<u32>` index
  (`cache_bytes`), and overlaps background gathers with GPU compute via
  byte-budgeted (`staging_bytes`) double-buffered pinned staging and
  `TicketRing`.

### Fixed

- Validated `cpu_validated_slots` (e.g., variable-row Trellis `row_offsets`) on
  CPU before GPU execution for direct-execution `ModelLoader` / adapter weights
  and quantized `SlabPool` groups (enforcing per-slot 3-D and per-item 2-D
  invariants via `piper-kernels` with atomic rollback on failure), and
  re-verified `FileFingerprint` on cached `DirectFileReader` handles so
  in-place checkpoint mutations fail closed with `CheckpointError`.

### Changed

- Renamed `ExpertPool` -> `SlabPool` (`ExpertViews` -> `SlabViews`,
  `ExpertWave` -> `SlabWave`, `ExpertFieldSource` -> `SlabFieldSource`,
  `SlotSchema.from_experts()` -> `SlotSchema.from_items()`) and migrated to
  `piper-kernels>=0.10.0rc2`'s unified `QuantizedWeight.from_storage()` +
  `variable_storage_slots` contract with a paged size-class payload arena
  (`arena.rs`), removing `MoESlotLayout` and all format-specific imports so
  mixed-bpw layers (e.g. 2.0/4.0/6.0-bpw Trellis) share one `SlabPool`.
- Unified `SlabPool` eviction and cross-class page rebalancing on one exact
  per-item EWMA (`0.9 * ewma + hits`): removed `policy.rs` (`s3_fifo`,
  `w_tinylfu`, `lru`) and the `policy=` argument on `SlabPool`, added
  turn-pause `SlabPool.rebalance(max_pages=4, min_gain_ratio=1.25)` (flips
  physical VRAM pages across size classes in place with zero GPU reallocation
  and zero CUDA/HIP Graph recapture, plus `"rebalances"` in `stats()`), and
  exposed pure-CPU `marginal_gain_per_mb()` / `marginal_loss_per_mb()` hooks.

## [0.1.0] - 2026-12-04

### Added

- Exclusive VRAM + GPU-mapped pinned host hybrid offload for `ExpertPool`:
  `load(vram_budget=... | max_slots=...)` automatically places experts that do
  not fit in VRAM into a single GPU-mapped pinned `host_slab` (`1.0x` placement,
  zero Tier 2a duplication, supporting full-VRAM, hybrid, and 0-VRAM modes).
- Unified CUDA/HIP Graph-safe `ExpertPool.views()` -> `ExpertViews` and
  step-boundary `ExpertPool.promote()` using 1 spare mapped-host slot for
  zero-memcpy pipelined D2H/H2D swaps, coalesced flat GPU slot-map updates
  without graph recapture, and poison-until-`unload()` recovery on post-mutation
  DMA failure.
- Zero-copy 1-D `Arc`-backed DLPack export (`MappedHostBuffer.as_dlpack()`)
  with unified RAII `MappedHostLease` counting blocking `close()` and `zero()`
  while PyTorch tensors or Rust schedulers reference mapped pinned host memory.
- Re-exported `resolve_device` and `resolve_path_strength` in
  `piper_loader.__all__` for direct downstream reuse.

### Changed

- Simplified `ExpertPool` (pre-1.0) around the unified graph-safe `views()` +
  `promote()` + prefill scratch `waves()` model: removed separate
  `resident_views()` / `ResidentExpertViews`, eager per-layer decode eviction
  (`stage_misses()`, `release_wave()`, `prefetch()`), and eager slab allocation
  in `ExpertPool.__init__()` (register groups, then call `load()`).

### Fixed

- Hardened untrusted `.safetensors` and sharded `.index.json` loading against
  Unix FIFO hangs (`O_NONBLOCK` before `fstat`/`is_file()` checks across
  `safetensors.rs` and `direct_io.rs`), duplicate JSON keys in headers /
  `__metadata__` / `weight_map`, overlapping or incomplete tensor `data_offsets`
  not covering `[0, payload_len)`, extreme tensor shapes (`ndim > 64` or
  `dim > i64::MAX`), and uppercase `.index.json` / `.safetensors` suffixes.
- Bounded metadata-only CPU reads in `QuantizedSpec._read_cpu_slots()`,
  `validate_cpu_slots_if_required()` (`16 MiB` ceiling), and
  `Adapter.from_state_dict()` `.alpha` parsing (reject non-scalar shapes before
  reading disk, `8 B` cap, and finite-value check).
- Guarded `HostStore._source_cache` (`register_cached()`, `unregister()`, and
  `weakref.finalize` eviction) with a reentrant `threading.RLock`, removing
  cache entries before Rust `unregister_weight()` to prevent concurrent
  duplicate/orphan registrations or stale-ID handoffs.

## [0.1.0rc3] - 2026-12-04

### Added

- `SafetensorsIndex.shard_metadata()` (per-shard `__metadata__` keyed by shard
  `Path` in deterministic shard order), `SafetensorsIndex.items()` / `.values()`,
  and merged sharded `SafetensorsIndex.metadata()` (fixing sharded
  `.safetensors.index.json` checkpoints dropping per-shard `__metadata__`,
  normalizing/deduplicating shard paths, bounding `.index.json` reads before
  allocation, and rejecting malformed non-object/non-string `__metadata__`).
- `CheckpointError` (subclassing `RuntimeError`) exported from `piper_loader` for
  malformed checkpoint headers, invalid sharded indices, and path-containment
  violations, plus typed `OSError` subclasses (`FileNotFoundError`, etc.) from
  Rust I/O errors.
- Bounded `FileSlice.read_bytes(max_bytes=...)` and `FileSlice.read_cpu(max_bytes=...)`
  rejecting slices above `max_bytes` before touching disk.
- Zero-I/O cached logical metadata properties on `QuantizedSpec`: `.shape`,
  `.dtype`, `.ndim`, and `.numel()`.

## [0.1.0rc2] - 2026-12-04

### Added

- `ExpertPool` lifecycle & VRAM budgeting (`load(max_slots=... | vram_budget=...)`,
  `unload()`, `slots_for_budget()`, `is_loaded`, `vram_bytes`), strict per-device
  scoping across streams, slabs, and `gpu_slot_maps` for single-process 2–4 GPU
  EP/TP, and `MoESlotLayout` (`convrot_int8`, uniform & 2-D variable-row
  `convrot_trellis`) zero-copy bridge to `piper_kernels.ops.MoEWeights`
  (`piper-kernels>=0.9.0rc6`).
- Metadata-only `FileSlice.reshape()` (preserving exact physical byte layout with
  zero disk I/O), `FileSlice.is_contiguous`, and `dim=1` (and negative-dim)
  `narrow()`/`split()` backed by Rust `SliceLayout` (`Contiguous`, `Strided2D`,
  `Gather`) and coalesced `<= 4 MiB` windowed `DirectFileReader::read_layout()`
  reads so each TP rank caches only its own column shard and transfers in one
  contiguous H2D DMA.
- Format-agnostic `QuantizedSpec.narrow()` and `.split()` delegating row and
  column shard planning to `piper-kernels>=0.9.0rc5` (`row_slice_plan` /
  `col_slice_plan`), supporting `ConvRotInt8Tensor`, uniform
  `ConvRotTrellisTensor`, and variable-row `ConvRotTrellisTensor` (reading only
  `row_offsets` once per split).
- Multi-GPU `CollectiveGroup` lifecycle manager (`piper_loader.CollectiveGroup`)
  bridging runtime-loaded `cudart`/`amdhip64` FFI (P2P probe/enablement, RAII
  `MappedHostBuffer` with portable/mapped/coherent flags, and WDDM
  `stream_query` flushes) with `piper_kernels.collectives` for 2–4 local GPUs.
- Module-first `ModelLoader` with hybrid VRAM residency (`load(vram_budget=...)`,
  `set_vram_budget()`, `unload()`, pre-load `resident_bytes` / `total_bytes` /
  `min_vram_bytes` sizing, tied-weight preservation) and explicit zero-string
  `stream(blocks, loader, next=...)` / `use(module, loader)` forward helpers
  verified recompile-free under `torch.compile(fullgraph=True, dynamic=True)`.

### Changed

- Replaced `ExpertPool.resize()` (which required 2× peak VRAM for D2D slab
  migration) with step-boundary `ExpertPool.unload()` + `ExpertPool.load()`
  releasing GPU buffers before allocating the new slab while keeping
  `HostStore` RAM warm.
- Replaced string-keyed `UnitLoader` (and internal `ResidentStore` /
  `BlockStreamer` wrappers) with `ModelLoader`, `stream()`, `use()`, and
  `HostStore.transfer_batch()`.
- Removed redundant `tickets` arguments from `HostStore.unregister()`,
  `HostStore.set_budgets()`, and `HostStore.clear_idle()` now that `HostStore`
  tracks per-ring/per-stream DMA leases internally.

### Fixed

- Scoped Rust `TicketRing` events and `HostStore`/`ExpertPool` async DMAs to
  each ring's bound GPU via `DeviceGuard`, kept `completed_ticket` watermarks
  contiguous across out-of-order streams, and tracked per-ring/per-stream
  in-flight DMA leases on `HostStore` Tier 2a slabs and the decoupled
  `BounceRing` so single-process multi-GPU loaders sharing one `HostStore`
  cannot cross-evict, self-evict on Tier 2b→2a promotion, race active Tier 2b
  bounce readers, or overwrite active DMA buffers.
- Made failed post-copy streaming staging (transcode or adapter merge) stamp a
  copy-stream drain ticket and roll back the slot so subsequent streaming or
  `unload()` recovers cleanly.
- Eliminated Python `id()`-reuse cache collisions in `HostStore.register_cached`
  (using OS `FileFingerprint` identity, canonical `SliceLayoutKey`, and
  `weakref.finalize`) and `build_adapter_plan` (using monotonic `Adapter` IDs).
- Fixed `validate_cpu_slots_if_required()` in `quantized.py` to build an
  all-`meta` wrapper shell before passing host `cpu_slots` to
  `validate_cpu_slots()`, fixing GPU transcoding of variable-row
  `ConvRotTrellisTensor` weights.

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
