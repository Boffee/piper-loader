use std::borrow::Borrow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

#[cfg(target_os = "linux")]
use super::linux_uring::PlatformAsyncReader;
#[cfg(windows)]
use super::windows_iocp::PlatformAsyncReader;

use super::os::{
    DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64, OpenedShardFile, read_direct_some,
    read_positional_exact,
};
use super::plan::{
    AsyncBatchOutcome, DIRECT_ASYNC_OPERATION_BYTES, ROW_ASYNC_OPERATION_BYTES, ReadOperation,
    ReadSpan, scatter_copy_pointer, validate_disjoint_ranges,
};
use crate::error::{LoaderError, Result};
use crate::io_pool::{IoPool, SendMutPointer, WorkerScratch};

const ROW_ASYNC_QUEUE_DEPTH: usize = 128;
const ROW_ASYNC_MIN_COMPLETE: usize = 16;
const DIRECT_ASYNC_QUEUE_DEPTH: usize = 32;
const DIRECT_ASYNC_MIN_COMPLETE: usize = 1;
const BUFFERED_DIRECT_MAX_SPANS: usize = 8;

/// Process-wide lazy `io_uring` ring for `DirectFileReader` (16 MiB registered buffer,
/// `512 KiB × QD=32`, zero registered FDs).
static SHARED_DIRECT_RING: OnceLock<Option<Mutex<PlatformAsyncReader>>> = OnceLock::new();

pub(super) fn get_shared_direct_ring() -> Option<&'static Mutex<PlatformAsyncReader>> {
    SHARED_DIRECT_RING
        .get_or_init(|| {
            PlatformAsyncReader::try_new_dynamic(
                DIRECT_ASYNC_OPERATION_BYTES,
                DIRECT_ASYNC_QUEUE_DEPTH,
                DIRECT_ASYNC_MIN_COMPLETE,
            )
            .map(Mutex::new)
        })
        .as_ref()
}

/// Execute one `ReadOperation` synchronously into `base_pointer` using `O_DIRECT` when active,
/// falling back to buffered `read_positional_exact` on short/failed direct reads.
///
/// # Safety
/// Caller must verify every span in `operation_spans` targets a strictly disjoint, in-bounds
/// byte range of the live destination buffer rooted at `base_pointer`.
unsafe fn read_single_operation_pointer(
    file: &OpenedShardFile,
    operation: ReadOperation,
    operation_spans: &[ReadSpan],
    base_pointer: SendMutPointer,
    scratch: &mut WorkerScratch,
) -> Result<()> {
    if operation_spans.is_empty() {
        return Ok(());
    }

    if file.primary_is_direct.load(Ordering::Acquire) {
        // Zero-bounce direct fast path for a single 4 KiB-aligned span.
        if let [span] = operation_spans {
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
                && read_positional_exact(&file.primary, span.offset, destination_slice).is_ok()
            {
                return Ok(());
            }
            // If direct `pread` into `destination_slice` failed (e.g. GPU-mapped host VM_IO/VM_PFNMAP
            // pages), fall through to `WorkerScratch` `O_DIRECT` before downgrading to buffered.
        }

        let stage = scratch.prepare_bounce_mut(operation.aligned_bytes)?;
        if let Ok(got) = read_direct_some(
            &file.primary,
            file.fingerprint.size_bytes,
            operation.aligned_start,
            stage,
        ) {
            let valid_limit = usize::try_from(
                file.fingerprint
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
                        base_pointer,
                    );
                }
                return Ok(());
            }
        }
        let _ = file.get_or_open_buffered_fallback()?;
    }

    let active_file = file.fallback.get().unwrap_or(&file.primary);
    // Avoid bouncing small-count buffered reads through `WorkerScratch`.
    if operation_spans.len() <= BUFFERED_DIRECT_MAX_SPANS {
        for span in operation_spans {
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
    unsafe { scatter_copy_pointer(buffer, span_start, operation_spans, base_pointer) };
    Ok(())
}

fn validate_span_ranges(spans: &[ReadSpan], destination_bytes: usize) -> Result<()> {
    for span in spans {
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

fn validate_disjoint_span_destinations(spans: &[ReadSpan]) -> Result<()> {
    if spans.len() > 1 {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        ranges
            .try_reserve_exact(spans.len())
            .map_err(|_| LoaderError::InvalidArgument("offset check allocation failed".into()))?;
        for span in spans {
            let end = span
                .destination_offset
                .checked_add(span.size_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("span destination offset overflowed".into())
                })?;
            if span.size_bytes > 0 {
                ranges.push((span.destination_offset, end));
            }
        }
        validate_disjoint_ranges(&mut ranges, "direct_io")?;
    }
    Ok(())
}

/// Execute `operations` (or subset `operation_indices`) via `IoPool` (or caller thread for 1 op).
///
/// # Safety
/// Every span in `spans` referenced by `operations` must lie within `destination`, and when
/// `assume_disjoint` is `true` those destination ranges must also be pairwise disjoint.
#[allow(clippy::too_many_arguments)]
unsafe fn read_operations_via_pool<F: Borrow<OpenedShardFile> + Sync>(
    files: &[F],
    file_index_base: usize,
    operations: &[ReadOperation],
    operation_indices: Option<&[usize]>,
    spans: &[ReadSpan],
    destination: &mut [u8],
    cancel: Option<&AtomicBool>,
    assume_disjoint: bool,
) -> Result<()> {
    let num_operations = operation_indices.map_or(operations.len(), |indices| indices.len());
    if num_operations == 0 {
        return Ok(());
    }
    if !assume_disjoint {
        validate_disjoint_span_destinations(spans)?;
    }
    let base_pointer = SendMutPointer(destination.as_mut_ptr());
    let pool = IoPool::get_global();
    let run_one = |index: usize, scratch: &mut WorkerScratch| {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(LoaderError::State("transfer cancelled".into()));
        }
        let operation = operations[operation_indices.map_or(index, |indices| indices[index])];
        let file = files[operation.file_index as usize - file_index_base].borrow();
        // SAFETY: Disjoint in-bounds destination slices verified above (or by caller), and
        // `run_parallel` drains every worker before returning.
        unsafe {
            read_single_operation_pointer(
                file,
                operation,
                &spans[operation.span_start..operation.span_end],
                base_pointer,
                scratch,
            )
        }
    };
    if num_operations == 1 {
        return pool.with_caller_scratch(|scratch| run_one(0, scratch));
    }
    pool.run_parallel(num_operations, 1, run_one)
}

/// Run `operations` through `ring` when `operations.len() > 1` (blocking or best-effort
/// `try_lock`), releasing the ring mutex before executing any `IoPool` fallback.
///
/// # Safety
/// Every span in `spans` referenced by `operations` must lie within `destination`, and when
/// `assume_disjoint` is `true` those destination ranges must also be pairwise disjoint.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_operations<F: Borrow<OpenedShardFile> + Sync>(
    ring: Option<&Mutex<PlatformAsyncReader>>,
    blocking_lock: bool,
    files: &[F],
    file_index_base: usize,
    operations: &[ReadOperation],
    spans: &[ReadSpan],
    destination: &mut [u8],
    cancel: Option<&AtomicBool>,
    assume_disjoint: bool,
) -> Result<()> {
    if operations.is_empty() {
        return Ok(());
    }
    if operations.len() > 1
        && let Some(ring_mutex) = ring
        && let Some(mut ring_guard) = if blocking_lock {
            Some(ring_mutex.lock())
        } else {
            ring_mutex.try_lock()
        }
    {
        let outcome = ring_guard.read_operations(
            files,
            file_index_base,
            operations,
            spans,
            destination,
            cancel,
        )?;
        drop(ring_guard);
        return match outcome {
            AsyncBatchOutcome::Done => Ok(()),
            AsyncBatchOutcome::FallbackAll => {
                // SAFETY: Caller upheld destination bounds (and disjointness if `assume_disjoint`).
                unsafe {
                    read_operations_via_pool(
                        files,
                        file_index_base,
                        operations,
                        None,
                        spans,
                        destination,
                        cancel,
                        assume_disjoint,
                    )
                }
            }
            AsyncBatchOutcome::FallbackOperations(fallback) => {
                // SAFETY: Caller upheld destination bounds (and disjointness if `assume_disjoint`).
                unsafe {
                    read_operations_via_pool(
                        files,
                        file_index_base,
                        operations,
                        Some(&fallback),
                        spans,
                        destination,
                        cancel,
                        assume_disjoint,
                    )
                }
            }
        };
    }
    // SAFETY: Caller upheld destination bounds (and disjointness if `assume_disjoint`).
    unsafe {
        read_operations_via_pool(
            files,
            file_index_base,
            operations,
            None,
            spans,
            destination,
            cancel,
            assume_disjoint,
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_operations<F: Borrow<OpenedShardFile>>(
        &mut self,
        _files: &[F],
        _file_index_base: usize,
        _operations: &[ReadOperation],
        _spans: &[ReadSpan],
        _destination: &mut [u8],
        _cancel: Option<&AtomicBool>,
    ) -> Result<AsyncBatchOutcome> {
        Ok(AsyncBatchOutcome::FallbackAll)
    }
}

/// High-QD async random-page reader for `RowStore`:
/// - Linux: `io_uring` (QD 128, 2 MiB registered aligned buffer + registered FDs)
/// - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP (QD 128)
/// - Fallback (1-op, buffered, restricted containers, other OS): shared `IoPool`
pub(crate) struct AsyncPageReader {
    inner: Option<Mutex<PlatformAsyncReader>>,
}

impl AsyncPageReader {
    pub(crate) fn new(files: &[OpenedShardFile]) -> Self {
        Self {
            inner: PlatformAsyncReader::try_new(
                files,
                ROW_ASYNC_OPERATION_BYTES,
                ROW_ASYNC_QUEUE_DEPTH,
                ROW_ASYNC_MIN_COMPLETE,
            )
            .map(Mutex::new),
        }
    }

    pub(crate) fn read_operations(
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
        // SAFETY: `validate_span_ranges` verified every span is in bounds of `destination`;
        // `assume_disjoint = false` checks disjointness before any `IoPool` fallback runs.
        unsafe {
            run_operations(
                self.inner.as_ref(),
                true,
                files,
                0,
                operations,
                spans,
                destination,
                None,
                false,
            )
        }
    }
}
