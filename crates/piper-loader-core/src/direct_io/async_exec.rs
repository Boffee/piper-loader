use std::borrow::Borrow;
use std::sync::OnceLock;

use parking_lot::Mutex;

#[cfg(target_os = "linux")]
use super::linux_uring::PlatformAsyncReader;
#[cfg(windows)]
use super::windows_iocp::PlatformAsyncReader;

use super::os::{
    DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64, OpenedShardFile, read_direct_some,
    read_positional_exact,
};
#[cfg(debug_assertions)]
use super::plan::validate_disjoint_ranges;
use super::plan::{
    AsyncBatchOutcome, DIRECT_ASYNC_OPERATION_BYTES, ROW_ASYNC_OPERATION_BYTES, ReadOperation,
    ReadSpan, scatter_copy_pointer,
};
use crate::error::{LoaderError, Result};
use crate::io_pool::{IoPool, SendMutPointer, WorkerScratch};

const ROW_ASYNC_QUEUE_DEPTH: usize = 128;
const ROW_ASYNC_MIN_COMPLETE: usize = 16;
const DIRECT_ASYNC_QUEUE_DEPTH: usize = 32;
const DIRECT_ASYNC_MIN_COMPLETE: usize = 1;
const BUFFERED_DIRECT_MAX_SPANS: usize = 8;

/// Lazy 2-ring `PlatformAsyncReader` pool: slot 0 is primary, slot 1 opens only on concurrent
/// contention so single-stream callers pay for at most one ring.
struct LazyRingPair {
    slots: [OnceLock<Option<Mutex<PlatformAsyncReader>>>; 2],
}

impl LazyRingPair {
    const fn new() -> Self {
        Self {
            slots: [OnceLock::new(), OnceLock::new()],
        }
    }

    fn with_primary(primary: Option<PlatformAsyncReader>) -> Self {
        let primary_slot = OnceLock::new();
        let _ = primary_slot.set(primary.map(Mutex::new));
        Self {
            slots: [primary_slot, OnceLock::new()],
        }
    }

    fn get_ring(
        &self,
        index: usize,
        init: &impl Fn() -> Option<PlatformAsyncReader>,
    ) -> Option<&Mutex<PlatformAsyncReader>> {
        self.slots[index]
            .get_or_init(|| init().map(Mutex::new))
            .as_ref()
    }

    fn acquire(
        &self,
        serialize_primary: bool,
        block_on_contention: bool,
        init: impl Fn() -> Option<PlatformAsyncReader>,
    ) -> Option<parking_lot::MutexGuard<'_, PlatformAsyncReader>> {
        let primary = self.get_ring(0, &init)?;
        if serialize_primary {
            return Some(primary.lock());
        }
        if let Some(guard) = primary.try_lock() {
            return Some(guard);
        }
        if let Some(guard) = self.get_ring(1, &init).and_then(Mutex::try_lock) {
            return Some(guard);
        }
        block_on_contention.then(|| primary.lock())
    }
}

/// Process-wide lazy 2-ring `io_uring` pool for `DirectFileReader` (16 MiB registered buffer
/// per active ring, `512 KiB × QD=32`, zero registered FDs).
static SHARED_DIRECT_RINGS: LazyRingPair = LazyRingPair::new();

fn init_shared_direct_ring() -> Option<PlatformAsyncReader> {
    PlatformAsyncReader::try_new_dynamic(
        DIRECT_ASYNC_OPERATION_BYTES,
        DIRECT_ASYNC_QUEUE_DEPTH,
        DIRECT_ASYNC_MIN_COMPLETE,
    )
}

pub(super) fn has_shared_direct_ring() -> bool {
    SHARED_DIRECT_RINGS
        .get_ring(0, &init_shared_direct_ring)
        .is_some()
}

/// Execute one `ReadOperation` synchronously into `base_pointers` using `O_DIRECT` when active,
/// falling back to buffered `read_positional_exact` on short/failed direct reads.
///
/// # Safety
/// Caller must verify every span in `operation_spans` targets a strictly disjoint, in-bounds
/// byte range of the live destination buffer rooted at `base_pointers[span.destination_index]`.
unsafe fn read_single_operation_pointer(
    file: &OpenedShardFile,
    operation: ReadOperation,
    operation_spans: &[ReadSpan],
    base_pointers: &[SendMutPointer],
    scratch: &mut WorkerScratch,
) -> Result<()> {
    if operation_spans.is_empty() {
        return Ok(());
    }

    if let Some(direct) = file.direct_file() {
        // Zero-bounce direct fast path for a single 4 KiB-aligned span.
        if let [span] = operation_spans {
            let base_pointer = base_pointers[span.destination_index as usize];
            // SAFETY: Caller verified `[span.destination_offset..+span.size_bytes)` is disjoint & in bounds.
            let destination_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base_pointer.0.add(span.destination_offset),
                    span.size_bytes,
                )
            };
            let mask = DIRECT_ALIGNMENT - 1;
            if ((destination_slice.as_ptr() as usize) & mask) == 0
                && (span.offset & (DIRECT_ALIGNMENT_U64 - 1)) == 0
                && (span.size_bytes & mask) == 0
                && read_positional_exact(direct, span.offset, destination_slice).is_ok()
            {
                return Ok(());
            }
            // If direct `pread` into `destination_slice` failed (e.g. GPU-mapped host VM_IO/VM_PFNMAP
            // pages), fall through to `WorkerScratch` `O_DIRECT` before downgrading to buffered.
        }

        let stage = scratch.prepare_bounce_mut(operation.aligned_bytes)?;
        if let Ok(got) = read_direct_some(
            direct,
            file.fingerprint().size_bytes,
            operation.aligned_start,
            stage,
        ) {
            let valid_limit = usize::try_from(
                file.fingerprint()
                    .size_bytes
                    .saturating_sub(operation.aligned_start),
            )
            .unwrap_or(usize::MAX);
            if got.min(valid_limit) >= operation.needed_end {
                // SAFETY: Caller verified disjoint in-bounds destination slices.
                unsafe {
                    scatter_copy_pointer(
                        stage,
                        operation.aligned_start,
                        operation_spans,
                        base_pointers,
                    );
                }
                return Ok(());
            }
        }
        let _ = file.get_or_open_buffered_fallback()?;
    }

    let active_file = file.buffered_file();
    // Avoid bouncing small-count buffered reads through `WorkerScratch`.
    if operation_spans.len() <= BUFFERED_DIRECT_MAX_SPANS {
        for span in operation_spans {
            let base_pointer = base_pointers[span.destination_index as usize];
            // SAFETY: Caller verified disjoint in-bounds destination slices.
            let destination_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base_pointer.0.add(span.destination_offset),
                    span.size_bytes,
                )
            };
            read_positional_exact(active_file, span.offset, destination_slice)?;
        }
        return Ok(());
    }

    let span_start = operation_spans[0].offset;
    let span_end = operation_spans
        .iter()
        .map(|span| span.offset + span.size_bytes as u64)
        .max()
        .unwrap_or(span_start);
    let span_bytes = usize::try_from(span_end - span_start)
        .map_err(|_| LoaderError::InvalidArgument("buffered read span overflowed".into()))?;
    if span_bytes == 0 {
        return Ok(());
    }
    let buffer = scratch.prepare_bounce_mut(span_bytes)?;
    read_positional_exact(active_file, span_start, buffer)?;
    // SAFETY: Caller verified disjoint in-bounds destination slices.
    unsafe { scatter_copy_pointer(buffer, span_start, operation_spans, base_pointers) };
    Ok(())
}

fn validate_span_ranges(spans: &[ReadSpan], destination_bytes: usize) -> Result<()> {
    for span in spans {
        if span.destination_index != 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "span destination_index {} out of bounds for single buffer",
                span.destination_index
            )));
        }
        let end = span
            .destination_offset
            .checked_add(span.size_bytes)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("span destination offset overflowed".into())
            })?;
        if end > destination_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "span destination range [{}..{end}) exceeds buffer length {destination_bytes}",
                span.destination_offset
            )));
        }
    }
    Ok(())
}

#[cfg(debug_assertions)]
fn assert_disjoint_span_destinations(spans: &[ReadSpan]) {
    if spans.len() <= 1 {
        return;
    }
    let mut ranges: Vec<(usize, usize)> = spans
        .iter()
        .filter(|span| span.size_bytes > 0)
        .map(|span| {
            (
                span.destination_offset,
                span.destination_offset + span.size_bytes,
            )
        })
        .collect();
    debug_assert!(
        validate_disjoint_ranges(&mut ranges, "AsyncPageReader::read_operations").is_ok(),
        "AsyncPageReader::read_operations caller passed overlapping destination spans"
    );
}

/// Execute `operations` (or subset `operation_indices`) via `IoPool` (or caller thread for 1 op).
///
/// # Safety
/// Every span in `spans` referenced by `operations` must lie within
/// `destinations[span.destination_index]` and be pairwise disjoint across all spans.
#[allow(clippy::too_many_arguments)]
unsafe fn read_operations_via_pool<F: Borrow<OpenedShardFile> + Sync>(
    files: &[F],
    file_index_base: usize,
    operations: &[ReadOperation],
    operation_indices: Option<&[usize]>,
    spans: &[ReadSpan],
    destinations: &mut [&mut [u8]],
) -> Result<()> {
    let num_operations = operation_indices.map_or(operations.len(), |indices| indices.len());
    if num_operations == 0 {
        return Ok(());
    }
    let single_pointer;
    let multi_pointers;
    let base_pointers: &[SendMutPointer] = if destinations.len() == 1 {
        single_pointer = [SendMutPointer(destinations[0].as_mut_ptr())];
        &single_pointer
    } else {
        multi_pointers = destinations
            .iter_mut()
            .map(|slice| SendMutPointer(slice.as_mut_ptr()))
            .collect::<Vec<_>>();
        &multi_pointers
    };
    let pool = IoPool::get_global();
    let run_one = |index: usize, scratch: &mut WorkerScratch| {
        let operation = operations[operation_indices.map_or(index, |indices| indices[index])];
        let file = files[operation.file_index as usize - file_index_base].borrow();
        // SAFETY: Caller upheld disjoint in-bounds destination slices, and `run_parallel`
        // drains every worker before returning.
        unsafe {
            read_single_operation_pointer(
                file,
                operation,
                &spans[operation.span_start..operation.span_end],
                base_pointers,
                scratch,
            )
        }
    };
    if num_operations == 1 {
        return pool.with_caller_scratch(|scratch| run_one(0, scratch));
    }
    pool.run_parallel(num_operations, 1, run_one)
}

/// Returns `true` when `operations` already saturates one `io_uring` ring (`>= QD`) and either
/// spans multiple disjoint LBA extents (where concurrent rings thrash random NVMe streams, e.g.
/// `4 x 4 MiB` MoE experts) or exceeds two rings' combined depth (`>= 2 * QD`). Contiguous
/// `<= 16 MiB` blocks (even with 33 ops from non-4K-aligned safetensors offsets) and low-QD
/// scattered batches (`< QD`, e.g. Small MoE) fan out across both lazy rings concurrently.
pub(super) fn is_primary_ring_serialized(operations: &[ReadOperation]) -> bool {
    if operations.len() < DIRECT_ASYNC_QUEUE_DEPTH {
        return false;
    }
    if operations.len() >= DIRECT_ASYNC_QUEUE_DEPTH * 2 {
        return true;
    }
    operations.windows(2).any(|pair| {
        pair[0].file_index != pair[1].file_index
            || pair[1].aligned_start
                > pair[0]
                    .aligned_start
                    .saturating_add(pair[0].aligned_bytes as u64)
                    .saturating_add(DIRECT_ASYNC_OPERATION_BYTES as u64)
    })
}

/// Acquire a direct `io_uring` ring guard for `DirectFileReader`.
pub(super) fn try_acquire_direct_ring(
    operations: &[ReadOperation],
) -> Option<parking_lot::MutexGuard<'static, PlatformAsyncReader>> {
    SHARED_DIRECT_RINGS.acquire(
        is_primary_ring_serialized(operations),
        false,
        init_shared_direct_ring,
    )
}

/// Run `operations` through an already-acquired `ring_guard` (when `Some`), releasing the guard
/// before executing any `IoPool` fallback.
///
/// # Safety
/// Every span in `spans` referenced by `operations` must lie within
/// `destinations[span.destination_index]` and be pairwise disjoint across all spans.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_operations_with_guard<F: Borrow<OpenedShardFile> + Sync>(
    ring_guard: Option<parking_lot::MutexGuard<'_, PlatformAsyncReader>>,
    files: &[F],
    file_index_base: usize,
    operations: &[ReadOperation],
    spans: &[ReadSpan],
    destinations: &mut [&mut [u8]],
) -> Result<()> {
    if operations.is_empty() {
        return Ok(());
    }
    if let Some(mut guard) = ring_guard {
        let outcome =
            guard.read_operations(files, file_index_base, operations, spans, destinations)?;
        drop(guard);
        return match outcome {
            AsyncBatchOutcome::Done => Ok(()),
            AsyncBatchOutcome::FallbackAll => {
                // SAFETY: Caller upheld destination bounds and pairwise disjointness.
                unsafe {
                    read_operations_via_pool(
                        files,
                        file_index_base,
                        operations,
                        None,
                        spans,
                        destinations,
                    )
                }
            }
            AsyncBatchOutcome::FallbackOperations(fallback) => {
                // SAFETY: Caller upheld destination bounds and pairwise disjointness.
                unsafe {
                    read_operations_via_pool(
                        files,
                        file_index_base,
                        operations,
                        Some(&fallback),
                        spans,
                        destinations,
                    )
                }
            }
        };
    }
    // SAFETY: Caller upheld destination bounds and pairwise disjointness.
    unsafe {
        read_operations_via_pool(
            files,
            file_index_base,
            operations,
            None,
            spans,
            destinations,
        )
    }
}

// --- Fallback platform stub (macOS / BSD) -----------------------------------

#[cfg(not(any(target_os = "linux", windows)))]
pub(super) struct PlatformAsyncReader;

#[cfg(not(any(target_os = "linux", windows)))]
impl PlatformAsyncReader {
    pub(super) fn try_new(
        _files: &[OpenedShardFile],
        _slot_bytes: usize,
        _queue_depth: usize,
        _min_complete: usize,
    ) -> Option<Self> {
        None
    }

    pub(super) fn try_new_dynamic(
        _slot_bytes: usize,
        _queue_depth: usize,
        _min_complete: usize,
    ) -> Option<Self> {
        None
    }

    pub(super) fn read_operations<F: Borrow<OpenedShardFile>>(
        &mut self,
        _files: &[F],
        _file_index_base: usize,
        _operations: &[ReadOperation],
        _spans: &[ReadSpan],
        _destinations: &mut [&mut [u8]],
    ) -> Result<AsyncBatchOutcome> {
        Ok(AsyncBatchOutcome::FallbackAll)
    }
}

/// High-QD async random-page reader for `RowStore`:
/// - Linux: 1–2 lazy `io_uring` rings (QD 128, 2 MiB registered aligned buffer + registered FDs;
///   ring 2 opens only on concurrent contention from pipelined 2-ring `TableLoader` workers)
/// - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (QD 128)
/// - Fallback (1-op, buffered, restricted containers, other OS): shared `IoPool`
pub(crate) struct AsyncPageReader {
    rings: LazyRingPair,
}

impl AsyncPageReader {
    fn init_row_ring(files: &[OpenedShardFile]) -> Option<PlatformAsyncReader> {
        PlatformAsyncReader::try_new(
            files,
            ROW_ASYNC_OPERATION_BYTES,
            ROW_ASYNC_QUEUE_DEPTH,
            ROW_ASYNC_MIN_COMPLETE,
        )
    }

    pub(crate) fn new(files: &[OpenedShardFile]) -> Self {
        Self {
            rings: LazyRingPair::with_primary(Self::init_row_ring(files)),
        }
    }

    /// Execute planned `operations` into `destination`.
    ///
    /// # Safety
    /// Every span in `spans` referenced by `operations` must target pairwise disjoint byte ranges
    /// within `destination` (verified via `debug_assert!` in debug builds).
    pub(crate) unsafe fn read_operations(
        &self,
        files: &[OpenedShardFile],
        operations: &[ReadOperation],
        spans: &[ReadSpan],
        destination: &mut [u8],
    ) -> Result<()> {
        if operations.is_empty() {
            return Ok(());
        }
        validate_span_ranges(spans, destination.len())?;
        #[cfg(debug_assertions)]
        assert_disjoint_span_destinations(spans);
        let guard = (operations.len() > 1)
            .then(|| {
                self.rings
                    .acquire(false, true, || Self::init_row_ring(files))
            })
            .flatten();
        let mut destinations = [destination];
        // SAFETY: `validate_span_ranges` verified bounds and caller guarantees pairwise disjointness.
        unsafe { run_operations_with_guard(guard, files, 0, operations, spans, &mut destinations) }
    }
}
