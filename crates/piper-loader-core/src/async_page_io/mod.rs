#[cfg(target_os = "linux")]
mod linux_uring;
#[cfg(windows)]
mod windows_iocp;

use std::fs::File;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

#[cfg(target_os = "linux")]
use linux_uring::PlatformAsyncReader;
#[cfg(windows)]
use windows_iocp::PlatformAsyncReader;

use crate::direct_io::{
    DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64, advise_random, open_file_maybe_direct,
    read_direct_some, read_positional_exact, validate_disjoint_ranges,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::get_os_page_bytes;
use crate::io_pool::{IoPool, SendMutPointer, WorkerScratch};
use crate::safetensors::FileFingerprint;

/// Maximum byte length of one coalesced fixed-slot async `O_DIRECT` / overlapped read.
const MAX_ASYNC_OPERATION_BYTES: usize = 16 * 1024;
#[cfg(any(target_os = "linux", windows))]
const ASYNC_QUEUE_DEPTH: usize = 128;

#[inline]
fn align_up_u64(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
}

/// One opened shard file held for the lifetime of a `RowStore`, with
/// lazy buffered fallback if `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` fails at runtime.
pub(crate) struct OpenedShardFile {
    pub(crate) fingerprint: FileFingerprint,
    pub(crate) primary: File,
    pub(crate) primary_is_direct: AtomicBool,
    pub(crate) fallback: OnceLock<File>,
    fallback_lock: Mutex<()>,
}

impl OpenedShardFile {
    pub(crate) fn open(fingerprint: FileFingerprint, direct_io: bool) -> Result<Self> {
        let (file, is_direct) = open_file_maybe_direct(&fingerprint.path, direct_io)?;
        fingerprint.validate_open_file(&file)?;
        if !is_direct {
            advise_random(&file);
        }
        Ok(Self {
            fingerprint,
            primary: file,
            primary_is_direct: AtomicBool::new(is_direct),
            fallback: OnceLock::new(),
            fallback_lock: Mutex::new(()),
        })
    }

    fn get_or_open_buffered_fallback(&self) -> Result<&File> {
        if let Some(file) = self.fallback.get() {
            return Ok(file);
        }
        let _guard = self.fallback_lock.lock();
        if let Some(file) = self.fallback.get() {
            return Ok(file);
        }
        let (file, _) = open_file_maybe_direct(&self.fingerprint.path, false)?;
        self.fingerprint.validate_open_file(&file)?;
        advise_random(&file);
        let _ = self.fallback.set(file);
        self.primary_is_direct.store(false, Ordering::Release);
        Ok(self.fallback.get().expect("fallback populated above"))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MissTask {
    pub(crate) file_index: u32,
    pub(crate) offset: u64,
    pub(crate) destination_offset: usize,
    pub(crate) size_bytes: usize,
}

/// One 4 KiB-aligned disk read covering one or more sorted misses in `[miss_start..miss_end)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadOperation {
    file_index: u32,
    aligned_start: u64,
    aligned_bytes: usize,
    needed_end: usize,
    miss_start: usize,
    miss_end: usize,
}

/// Collapse sorted `misses` (ordered by `(file_index, offset)`) into 4 KiB-aligned
/// `ReadOperation`s, merging misses that share a 4 KiB page or touch adjacent pages up to
/// `MAX_ASYNC_OPERATION_BYTES` with zero wasted gap bytes.
pub(crate) fn plan_read_operations(misses: &[MissTask]) -> Result<Vec<ReadOperation>> {
    let page = get_os_page_bytes().max(DIRECT_ALIGNMENT);
    let max_bytes = (isize::MAX as usize) - (page - 1);
    let mut operations: Vec<ReadOperation> = Vec::new();
    operations
        .try_reserve(misses.len().min(4096))
        .map_err(|_| {
            LoaderError::InvalidArgument("read operation plan allocation failed".into())
        })?;

    for (index, miss) in misses.iter().enumerate() {
        let aligned_start = miss.offset & !(DIRECT_ALIGNMENT_U64 - 1);
        let miss_end_offset = miss
            .offset
            .checked_add(miss.size_bytes as u64)
            .ok_or_else(|| LoaderError::InvalidArgument("read miss offset overflowed".into()))?;
        let aligned_end = align_up_u64(miss_end_offset, DIRECT_ALIGNMENT_U64)
            .ok_or_else(|| LoaderError::InvalidArgument("aligned read end overflowed".into()))?;
        let aligned_bytes = usize::try_from(aligned_end - aligned_start)
            .ok()
            .filter(|&size| size <= max_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("direct read size overflowed".into()))?;
        let needed_end = usize::try_from(miss_end_offset - aligned_start)
            .ok()
            .filter(|&size| size <= aligned_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("read miss span overflowed".into()))?;

        if let Some(current) = operations.last_mut() {
            let current_end = current.aligned_start + current.aligned_bytes as u64;
            let merged_end = current_end.max(aligned_end);
            if current.file_index == miss.file_index
                && aligned_start <= current_end
                && merged_end - current.aligned_start <= MAX_ASYNC_OPERATION_BYTES as u64
            {
                current.aligned_bytes = (merged_end - current.aligned_start) as usize;
                current.needed_end = current
                    .needed_end
                    .max((miss_end_offset - current.aligned_start) as usize);
                current.miss_end = index + 1;
                continue;
            }
        }
        operations.try_reserve(1).map_err(|_| {
            LoaderError::InvalidArgument("read operation plan allocation failed".into())
        })?;
        operations.push(ReadOperation {
            file_index: miss.file_index,
            aligned_start,
            aligned_bytes,
            needed_end,
            miss_start: index,
            miss_end: index + 1,
        });
    }
    Ok(operations)
}

#[cfg(any(target_os = "linux", windows))]
struct AsyncSlots {
    free: [u8; ASYNC_QUEUE_DEPTH],
    num_free: usize,
    slot_to_operation: [usize; ASYNC_QUEUE_DEPTH],
}

#[cfg(any(target_os = "linux", windows))]
impl AsyncSlots {
    fn new() -> Self {
        Self {
            free: std::array::from_fn(|index| index as u8),
            num_free: ASYNC_QUEUE_DEPTH,
            slot_to_operation: [0; ASYNC_QUEUE_DEPTH],
        }
    }

    #[inline]
    fn take(&mut self, operation_index: usize) -> usize {
        self.num_free -= 1;
        let slot = self.free[self.num_free] as usize;
        self.slot_to_operation[slot] = operation_index;
        slot
    }

    #[inline]
    fn release(&mut self, slot: usize) {
        self.free[self.num_free] = slot as u8;
        self.num_free += 1;
    }

    /// Scatter a completed async slot into `destination` if `bytes_read` covers all misses in
    /// the operation, otherwise push the operation index onto `fallback`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish(
        &mut self,
        slot: usize,
        bytes_read: Option<usize>,
        buffer_base: *const u8,
        files: &[OpenedShardFile],
        operations: &[ReadOperation],
        misses: &[MissTask],
        destination: &mut [u8],
        fallback: &mut Vec<usize>,
    ) {
        let operation_index = self.slot_to_operation[slot];
        let operation = operations[operation_index];
        let operation_misses = &misses[operation.miss_start..operation.miss_end];
        let needed_end = operation.needed_end;
        let valid_limit = usize::try_from(
            files[operation.file_index as usize]
                .fingerprint
                .size_bytes
                .saturating_sub(operation.aligned_start),
        )
        .unwrap_or(usize::MAX);
        if let Some(got) = bytes_read
            && got.min(valid_limit) >= needed_end
        {
            // SAFETY: Completion arrived for `slot`, so this slice is exclusively readable on the
            // caller thread and `needed_end <= operation.aligned_bytes <= MAX_ASYNC_OPERATION_BYTES`.
            let source = unsafe {
                std::slice::from_raw_parts(
                    buffer_base.add(slot * MAX_ASYNC_OPERATION_BYTES),
                    needed_end,
                )
            };
            for miss in operation_misses {
                let relative = (miss.offset - operation.aligned_start) as usize;
                destination[miss.destination_offset..miss.destination_offset + miss.size_bytes]
                    .copy_from_slice(&source[relative..relative + miss.size_bytes]);
            }
        } else {
            fallback.push(operation_index);
        }
        self.release(slot);
    }
}

#[cfg(any(target_os = "linux", windows))]
fn partition_operations(
    operations: &[ReadOperation],
    files: &[OpenedShardFile],
    mut is_eligible: impl FnMut(&ReadOperation, &OpenedShardFile) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut eligible = Vec::with_capacity(operations.len());
    let mut fallback = Vec::new();
    for (index, operation) in operations.iter().enumerate() {
        let file = &files[operation.file_index as usize];
        if operation.aligned_bytes <= MAX_ASYNC_OPERATION_BYTES
            && file.primary_is_direct.load(Ordering::Acquire)
            && is_eligible(operation, file)
        {
            eligible.push(index);
        } else {
            fallback.push(index);
        }
    }
    (eligible, fallback)
}

#[inline]
unsafe fn scatter_pointer(
    source: &[u8],
    base_offset: u64,
    operation_misses: &[MissTask],
    base_pointer: SendMutPointer,
) {
    for miss in operation_misses {
        let relative = (miss.offset - base_offset) as usize;
        // SAFETY: Caller verified all miss ranges are disjoint and within `destination`, which
        // stays live until all workers drain.
        let destination_slice = unsafe {
            std::slice::from_raw_parts_mut(
                base_pointer.0.add(miss.destination_offset),
                miss.size_bytes,
            )
        };
        destination_slice.copy_from_slice(&source[relative..relative + miss.size_bytes]);
    }
}

/// Execute one `ReadOperation` synchronously into `base_pointer` using `O_DIRECT` when active,
/// falling back to buffered `read_positional_exact` on short/failed direct reads.
unsafe fn read_single_operation_pointer(
    file: &OpenedShardFile,
    operation: ReadOperation,
    operation_misses: &[MissTask],
    base_pointer: SendMutPointer,
    scratch: &mut WorkerScratch,
) -> Result<()> {
    if file.primary_is_direct.load(Ordering::Acquire) {
        let needed_end = operation.needed_end;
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
            if got.min(valid_limit) >= needed_end {
                // SAFETY: Caller verified disjoint in-bounds destination slices.
                unsafe {
                    scatter_pointer(
                        stage,
                        operation.aligned_start,
                        operation_misses,
                        base_pointer,
                    )
                };
                return Ok(());
            }
        }
        let _ = file.get_or_open_buffered_fallback()?;
    }
    let active_file = file.fallback.get().unwrap_or(&file.primary);
    if operation_misses.len() == 1 {
        let miss = operation_misses[0];
        // SAFETY: Caller verified `[miss.destination_offset..miss.destination_offset + miss.size_bytes)`
        // is disjoint & in bounds.
        let destination_slice = unsafe {
            std::slice::from_raw_parts_mut(
                base_pointer.0.add(miss.destination_offset),
                miss.size_bytes,
            )
        };
        return read_positional_exact(active_file, miss.offset, destination_slice);
    }
    let span_start = operation_misses[0].offset;
    let span_end = operation_misses
        .iter()
        .map(|miss| miss.offset + miss.size_bytes as u64)
        .max()
        .unwrap_or(span_start);
    let span_bytes = usize::try_from(span_end - span_start)
        .map_err(|_| LoaderError::InvalidArgument("buffered read span overflowed".into()))?;
    let buffer = scratch.prepare_bounce_mut(span_bytes)?;
    read_positional_exact(active_file, span_start, buffer)?;
    // SAFETY: Caller verified disjoint in-bounds destination slices.
    unsafe { scatter_pointer(buffer, span_start, operation_misses, base_pointer) };
    Ok(())
}

fn validate_miss_ranges(misses: &[MissTask], destination_bytes: usize) -> Result<()> {
    for miss in misses {
        let end = miss
            .destination_offset
            .checked_add(miss.size_bytes)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("miss destination offset overflowed".into())
            })?;
        if end > destination_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "miss destination range [{}..{end}) exceeds buffer length {destination_bytes}",
                miss.destination_offset
            )));
        }
    }
    Ok(())
}

fn validate_disjoint_destination_ranges(misses: &[MissTask]) -> Result<()> {
    if misses.len() > 1 {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        ranges
            .try_reserve_exact(misses.len())
            .map_err(|_| LoaderError::InvalidArgument("offset check allocation failed".into()))?;
        for miss in misses {
            let end = miss
                .destination_offset
                .checked_add(miss.size_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("miss destination offset overflowed".into())
                })?;
            ranges.push((miss.destination_offset, end));
        }
        validate_disjoint_ranges(&mut ranges, "async_page_io")?;
    }
    Ok(())
}

fn read_operations_via_pool(
    files: &[OpenedShardFile],
    operations: &[ReadOperation],
    operation_indices: Option<&[usize]>,
    misses: &[MissTask],
    destination: &mut [u8],
) -> Result<()> {
    let num_operations = operation_indices.map_or(operations.len(), |indices| indices.len());
    if num_operations == 0 {
        return Ok(());
    }
    validate_disjoint_destination_ranges(misses)?;
    let base_pointer = SendMutPointer(destination.as_mut_ptr());
    let pool = IoPool::get_global();
    let run_one = |index: usize, scratch: &mut WorkerScratch| {
        let operation = operations[operation_indices.map_or(index, |indices| indices[index])];
        // SAFETY: Disjoint in-bounds destination slices verified above, and `run_parallel` drains
        // every worker before returning.
        unsafe {
            read_single_operation_pointer(
                &files[operation.file_index as usize],
                operation,
                &misses[operation.miss_start..operation.miss_end],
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

/// Outcome of a platform async batch attempt; any remaining fallback operation indices are executed
/// via `IoPool` after releasing the ring mutex.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
enum AsyncBatchOutcome {
    Done,
    FallbackAll,
    FallbackOperations(Vec<usize>),
}

// --- Fallback platform stub (macOS / BSD) -----------------------------------

#[cfg(not(any(target_os = "linux", windows)))]
struct PlatformAsyncReader;

#[cfg(not(any(target_os = "linux", windows)))]
impl PlatformAsyncReader {
    fn try_new(_files: &[OpenedShardFile]) -> Option<Self> {
        None
    }

    fn read_operations(
        &mut self,
        _files: &[OpenedShardFile],
        _operations: &[ReadOperation],
        _misses: &[MissTask],
        _destination: &mut [u8],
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
            inner: PlatformAsyncReader::try_new(files).map(Mutex::new),
        }
    }

    pub(crate) fn read_operations(
        &self,
        files: &[OpenedShardFile],
        operations: &[ReadOperation],
        misses: &[MissTask],
        destination: &mut [u8],
    ) -> Result<()> {
        if operations.is_empty() {
            return Ok(());
        }
        validate_miss_ranges(misses, destination.len())?;
        // Single operation avoids mutex acquisition and runs directly on the caller thread.
        if operations.len() == 1 {
            return read_operations_via_pool(files, operations, None, misses, destination);
        }
        if let Some(ref locked) = self.inner {
            let outcome = locked
                .lock()
                .read_operations(files, operations, misses, destination)?;
            // Ring mutex is released before executing any `IoPool` fallback.
            return match outcome {
                AsyncBatchOutcome::Done => Ok(()),
                AsyncBatchOutcome::FallbackAll => {
                    read_operations_via_pool(files, operations, None, misses, destination)
                }
                AsyncBatchOutcome::FallbackOperations(fallback) => read_operations_via_pool(
                    files,
                    operations,
                    Some(&fallback),
                    misses,
                    destination,
                ),
            };
        }
        read_operations_via_pool(files, operations, None, misses, destination)
    }
}
