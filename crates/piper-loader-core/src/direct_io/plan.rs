#[cfg(any(target_os = "linux", windows))]
use std::borrow::Borrow;

#[cfg(any(target_os = "linux", windows))]
use super::os::OpenedShardFile;
use super::os::{DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64};
use crate::error::{LoaderError, Result};
use crate::host_memory::resolve_aligned_size;
use crate::io_pool::SendMutPointer;
use crate::safetensors::{FileFingerprint, SliceLayout};

#[cfg(any(target_os = "linux", windows))]
pub(super) const MAX_ASYNC_QUEUE_DEPTH: usize = 128;

/// Maximum aligned I/O window for `RowStore` fixed-slot async page reads.
pub(crate) const ROW_ASYNC_OPERATION_BYTES: usize = 16 * 1024;
/// Maximum aligned I/O window for `DirectFileReader` on Linux `io_uring` (`512 KiB × QD=32`).
pub(super) const DIRECT_ASYNC_OPERATION_BYTES: usize = 512 * 1024;
/// Maximum aligned I/O window for buffered (`direct_io=false`) `IoPool` scatter reads
/// (saturates 16 `IoPool` workers on 4 MiB page-cache reads without bouncing small spans).
pub(super) const POOL_BUFFERED_OPERATION_BYTES: usize = 256 * 1024;
/// Maximum aligned I/O window for direct `IoPool` fallback (fits `IoPool`'s 1 MiB bounce
/// retention cap and keeps 16 workers within the NVMe sweet spot).
pub(super) const POOL_SCATTER_OPERATION_BYTES: usize = 1024 * 1024;

const UNCONDITIONAL_GAP_BYTES: u64 = 16 * 1024;
const SMALL_SPAN_GAP_BYTES: u64 = 64 * 1024;
const SMALL_SPAN_MAX_BYTES: usize = 32 * 1024;
const ALIGN_CUT_BYTES: u64 = 128 * 1024;

/// One contiguous file-to-destination copy span inside a planned read batch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadSpan {
    pub(crate) file_index: u32,
    pub(crate) offset: u64,
    pub(crate) destination_index: u32,
    pub(crate) destination_offset: usize,
    pub(crate) size_bytes: usize,
}

/// One 4 KiB-aligned disk read covering sorted spans `[span_start..span_end)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadOperation {
    pub(crate) file_index: u32,
    pub(crate) aligned_start: u64,
    pub(crate) aligned_bytes: usize,
    pub(crate) needed_end: usize,
    pub(crate) span_start: usize,
    pub(crate) span_end: usize,
}

/// Planning policy differentiating random row gathers (`RowStore`) from coalesced
/// weight/slice scatter reads (`DirectFileReader`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlanConfig {
    pub(crate) max_operation_bytes: usize,
    pub(crate) coalesce_gaps: bool,
}

impl PlanConfig {
    pub(crate) const ROW_STORE: Self = Self {
        max_operation_bytes: ROW_ASYNC_OPERATION_BYTES,
        coalesce_gaps: false,
    };

    #[must_use]
    pub(super) const fn scatter(max_operation_bytes: usize) -> Self {
        Self {
            max_operation_bytes,
            coalesce_gaps: true,
        }
    }
}

/// Reject overlapping `(buffer_index, start, end)` destination ranges before parallel or GPU writes.
pub(super) fn validate_disjoint_buffer_ranges(
    ranges: &mut [(u32, usize, usize)],
    label: &str,
) -> Result<()> {
    if ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(buffer, start, _)| (buffer, start));
        for pair in ranges.windows(2) {
            if pair[0].0 == pair[1].0 && pair[0].2 > pair[1].1 {
                return Err(LoaderError::InvalidArgument(format!(
                    "overlapping destination ranges in {label}: buf {} [{}..{}) and [{}..{})",
                    pair[0].0, pair[0].1, pair[0].2, pair[1].1, pair[1].2
                )));
            }
        }
    }
    Ok(())
}

/// Reject overlapping `[start..end)` destination ranges before parallel or GPU writes.
pub(crate) fn validate_disjoint_ranges(ranges: &mut [(usize, usize)], label: &str) -> Result<()> {
    if ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "overlapping destination ranges in {label}: [{}..{}) and [{}..{})",
                    pair[0].0, pair[0].1, pair[1].0, pair[1].1
                )));
            }
        }
    }
    Ok(())
}

#[inline]
pub(super) const fn align_down_u64(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    value & !(alignment - 1)
}

#[inline]
pub(super) fn align_up_u64(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded & !(alignment - 1))
}

#[inline]
fn can_bridge_gap(
    gap_bytes: u64,
    previous_bytes: usize,
    next_bytes: usize,
    config: PlanConfig,
) -> bool {
    config.coalesce_gaps
        && (gap_bytes <= UNCONDITIONAL_GAP_BYTES
            || (gap_bytes <= SMALL_SPAN_GAP_BYTES
                && previous_bytes <= SMALL_SPAN_MAX_BYTES
                && next_bytes <= SMALL_SPAN_MAX_BYTES))
}

/// Sort `spans` by `(file_index, offset)` and build strictly disjoint 4 KiB-aligned
/// `ReadOperation`s according to `config`.
///
/// Consecutive spans are coalesced into maximal aligned runs (always merging touching/overlapping
/// 4 KiB pages, plus smart gap bridging when `config.coalesce_gaps` is `true`) and
/// balanced-partitioned on strictly aligned boundaries `<= max_operation_bytes`, guaranteeing
/// zero 4 KiB LBA overlaps across the entire batch and updating `spans` with any clipped
/// sub-spans.
pub(crate) fn plan_read_operations(
    spans: &mut Vec<ReadSpan>,
    config: PlanConfig,
) -> Result<Vec<ReadOperation>> {
    spans.retain(|span| span.size_bytes > 0);
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    if spans.len() > 1 {
        spans.sort_unstable_by_key(|span| (span.file_index, span.offset));
    }
    let (_, page) = resolve_aligned_size(DIRECT_ALIGNMENT)?;
    let max_bytes = (isize::MAX as usize) - (page - 1);

    let max_op = (config.max_operation_bytes.max(DIRECT_ALIGNMENT) & !(DIRECT_ALIGNMENT - 1))
        .min(max_bytes & !(DIRECT_ALIGNMENT - 1));
    let max_op_u64 = max_op as u64;
    let align_cut = if config.coalesce_gaps {
        let align_cut_raw = ALIGN_CUT_BYTES.min(max_op_u64);
        1u64 << (u64::BITS - 1 - align_cut_raw.leading_zeros())
    } else {
        DIRECT_ALIGNMENT_U64
    };

    // Pre-validate every span's end offset and aligned bounds before partitioning.
    let mut bounds: Vec<(u64, u64, u64)> = Vec::new();
    bounds
        .try_reserve_exact(spans.len())
        .map_err(|_| LoaderError::InvalidArgument("read plan bounds allocation failed".into()))?;
    for span in spans.iter() {
        let span_end = span
            .offset
            .checked_add(span.size_bytes as u64)
            .ok_or_else(|| LoaderError::InvalidArgument("read span offset overflowed".into()))?;
        let aligned_start = align_down_u64(span.offset, DIRECT_ALIGNMENT_U64);
        let aligned_end = align_up_u64(span_end, DIRECT_ALIGNMENT_U64)
            .ok_or_else(|| LoaderError::InvalidArgument("aligned read end overflowed".into()))?;
        bounds.push((span_end, aligned_start, aligned_end));
    }

    let mut planned_spans: Vec<ReadSpan> = Vec::with_capacity(spans.len());
    let mut operations: Vec<ReadOperation> = Vec::new();
    let mut index = 0usize;
    while index < spans.len() {
        let file_index = spans[index].file_index;
        let run_start_idx = index;
        let (_, run_aligned_start, mut run_aligned_end) = bounds[index];
        let mut run_tail_bytes = spans[index].size_bytes;
        index += 1;

        while index < spans.len() && spans[index].file_index == file_index {
            let (_, span_aligned_start, span_aligned_end) = bounds[index];
            let merge = if span_aligned_start <= run_aligned_end {
                true
            } else {
                can_bridge_gap(
                    span_aligned_start - run_aligned_end,
                    run_tail_bytes,
                    spans[index].size_bytes,
                    config,
                )
            };
            if !merge {
                break;
            }
            if span_aligned_end >= run_aligned_end {
                run_aligned_end = span_aligned_end;
                run_tail_bytes = spans[index].size_bytes;
            }
            index += 1;
        }
        let run_end_idx = index;
        let run_bytes = run_aligned_end - run_aligned_start;

        if run_bytes <= max_op_u64 {
            let span_start = planned_spans.len();
            let mut max_end = run_aligned_start;
            for j in run_start_idx..run_end_idx {
                planned_spans.push(spans[j]);
                max_end = max_end.max(bounds[j].0);
            }
            operations.push(ReadOperation {
                file_index,
                aligned_start: run_aligned_start,
                aligned_bytes: run_bytes as usize,
                needed_end: (max_end - run_aligned_start) as usize,
                span_start,
                span_end: planned_spans.len(),
            });
            continue;
        }

        // Balanced-partition `[run_aligned_start..run_aligned_end)` into `num_chunks` strictly
        // disjoint aligned slices `<= max_op`, clipping any straddling spans cleanly.
        let num_chunks = run_bytes.div_ceil(max_op_u64);
        let mut cursor = run_start_idx;
        let mut chunk_start = run_aligned_start;
        for chunk_index in 1..=num_chunks {
            let chunk_end = if chunk_index == num_chunks {
                run_aligned_end
            } else {
                let remaining_chunks = num_chunks - chunk_index;
                let ideal = run_aligned_start
                    + (((run_bytes as u128) * (chunk_index as u128)) / (num_chunks as u128)) as u64;
                let rounded = align_down_u64(ideal.saturating_add(align_cut / 2), align_cut);
                let min_from_end = run_aligned_end.saturating_sub(remaining_chunks * max_op_u64);
                let lo = (chunk_start + DIRECT_ALIGNMENT_U64).max(min_from_end);
                let hi = chunk_start
                    .saturating_add(max_op_u64)
                    .min(run_aligned_end - remaining_chunks * DIRECT_ALIGNMENT_U64);
                let lo_aligned = align_up_u64(lo, align_cut).unwrap_or(u64::MAX);
                let hi_aligned = align_down_u64(hi, align_cut);
                if lo_aligned <= hi_aligned {
                    rounded.clamp(lo_aligned, hi_aligned)
                } else {
                    rounded.clamp(lo, hi)
                }
            };

            let span_start = planned_spans.len();
            let mut min_offset = u64::MAX;
            let mut max_end = 0u64;
            while cursor < run_end_idx && bounds[cursor].0 <= chunk_start {
                cursor += 1;
            }
            for j in cursor..run_end_idx {
                let span = spans[j];
                if span.offset >= chunk_end {
                    break;
                }
                let span_end = bounds[j].0;
                if span_end <= chunk_start {
                    continue;
                }
                let overlap_start = span.offset.max(chunk_start);
                let overlap_end = span_end.min(chunk_end);
                planned_spans.push(ReadSpan {
                    file_index,
                    offset: overlap_start,
                    destination_index: span.destination_index,
                    destination_offset: span.destination_offset
                        + (overlap_start - span.offset) as usize,
                    size_bytes: (overlap_end - overlap_start) as usize,
                });
                min_offset = min_offset.min(overlap_start);
                max_end = max_end.max(overlap_end);
            }
            if planned_spans.len() > span_start {
                let win_start = align_down_u64(min_offset, DIRECT_ALIGNMENT_U64).max(chunk_start);
                let win_end = align_up_u64(max_end, DIRECT_ALIGNMENT_U64)
                    .expect("max_end <= chunk_end <= run_aligned_end")
                    .min(chunk_end);
                operations.push(ReadOperation {
                    file_index,
                    aligned_start: win_start,
                    aligned_bytes: (win_end - win_start) as usize,
                    needed_end: (max_end - win_start) as usize,
                    span_start,
                    span_end: planned_spans.len(),
                });
            }
            chunk_start = chunk_end;
        }
    }

    *spans = planned_spans;
    Ok(operations)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expand_layout_range(
    fingerprint: &FileFingerprint,
    layout: &SliceLayout,
    start_byte: usize,
    destination_index: u32,
    destination_offset: usize,
    size_bytes: usize,
    require_full: bool,
    file_index: u32,
    spans: &mut Vec<ReadSpan>,
) -> Result<()> {
    let end_byte = start_byte.checked_add(size_bytes).ok_or_else(|| {
        LoaderError::InvalidArgument("layout read range start + size overflowed".into())
    })?;
    match layout {
        SliceLayout::Contiguous { offset } => {
            let file_offset = offset.checked_add(start_byte as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("contiguous layout offset overflowed".into())
            })?;
            if size_bytes == 0 {
                return Ok(());
            }
            let end = file_offset.checked_add(size_bytes as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("read offset + length overflowed".into())
            })?;
            if end > fingerprint.size_bytes {
                return Err(LoaderError::Checkpoint(format!(
                    "read range [{file_offset}, {end}) exceeds file length {}",
                    fingerprint.size_bytes
                )));
            }
            spans.push(ReadSpan {
                file_index,
                offset: file_offset,
                destination_index,
                destination_offset,
                size_bytes,
            });
            Ok(())
        }
        SliceLayout::Strided2D {
            offset,
            chunk_bytes,
            stride_bytes,
            num_chunks,
        } => {
            let total = chunk_bytes.checked_mul(*num_chunks).ok_or_else(|| {
                LoaderError::InvalidArgument("strided layout byte size overflowed".into())
            })?;
            if (require_full && size_bytes != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "strided layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if size_bytes == 0 {
                return Ok(());
            }
            let first_end = offset.checked_add(*chunk_bytes as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("strided layout range overflowed".into())
            })?;
            let last_end = ((*num_chunks - 1) as u64)
                .checked_mul(*stride_bytes)
                .and_then(|delta| offset.checked_add(delta))
                .and_then(|base| base.checked_add(*chunk_bytes as u64))
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("strided layout end overflowed".into())
                })?;
            if first_end > fingerprint.size_bytes || last_end > fingerprint.size_bytes {
                return Err(LoaderError::Checkpoint(format!(
                    "strided read end ({}) exceeds file length {}",
                    first_end.max(last_end),
                    fingerprint.size_bytes
                )));
            }
            let (mut remaining, mut chunk_index, mut in_chunk, mut current_destination) = (
                size_bytes,
                start_byte / *chunk_bytes,
                start_byte % *chunk_bytes,
                destination_offset,
            );
            while remaining > 0 {
                let take = (*chunk_bytes - in_chunk).min(remaining);
                let file_offset = *offset + (chunk_index as u64) * *stride_bytes + in_chunk as u64;
                spans.push(ReadSpan {
                    file_index,
                    offset: file_offset,
                    destination_index,
                    destination_offset: current_destination,
                    size_bytes: take,
                });
                current_destination += take;
                remaining -= take;
                chunk_index += 1;
                in_chunk = 0;
            }
            Ok(())
        }
        SliceLayout::Gather {
            spans: gather_spans,
        } => {
            let mut total = 0usize;
            for &(file_offset, span_bytes) in gather_spans.iter() {
                total = total.checked_add(span_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather layout byte size overflowed".into())
                })?;
                let end = file_offset.checked_add(span_bytes as u64).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather span offset overflowed".into())
                })?;
                if end > fingerprint.size_bytes {
                    return Err(LoaderError::Checkpoint(format!(
                        "gather read range [{file_offset}, {end}) exceeds file length {}",
                        fingerprint.size_bytes
                    )));
                }
            }
            if (require_full && size_bytes != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if size_bytes == 0 {
                return Ok(());
            }
            let (mut position, mut current_destination) = (0usize, destination_offset);
            for &(file_offset, span_bytes) in gather_spans.iter() {
                let span_end = position + span_bytes;
                if span_end > start_byte && position < end_byte {
                    let overlap_start = start_byte.max(position);
                    let overlap_end = end_byte.min(span_end);
                    let take = overlap_end - overlap_start;
                    spans.push(ReadSpan {
                        file_index,
                        offset: file_offset + (overlap_start - position) as u64,
                        destination_index,
                        destination_offset: current_destination,
                        size_bytes: take,
                    });
                    current_destination += take;
                }
                position = span_end;
                if position >= end_byte {
                    break;
                }
            }
            Ok(())
        }
    }
}

#[inline]
pub(super) unsafe fn scatter_copy_pointer(
    source: &[u8],
    base_offset: u64,
    operation_spans: &[ReadSpan],
    base_pointers: &[SendMutPointer],
) {
    for span in operation_spans {
        let relative = (span.offset - base_offset) as usize;
        let base_pointer = base_pointers[span.destination_index as usize];
        // SAFETY: Caller verified every span's destination range is strictly disjoint and in
        // bounds of `destinations[destination_index]`, which remains live until all workers drain.
        let destination_slice = unsafe {
            std::slice::from_raw_parts_mut(
                base_pointer.0.add(span.destination_offset),
                span.size_bytes,
            )
        };
        destination_slice.copy_from_slice(&source[relative..relative + span.size_bytes]);
    }
}

/// Outcome of a platform async batch attempt; any remaining fallback operation indices are executed
/// via `IoPool` after releasing the ring mutex.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
pub(super) enum AsyncBatchOutcome {
    Done,
    FallbackAll,
    FallbackOperations(Vec<usize>),
}

#[cfg(any(target_os = "linux", windows))]
const _: () = assert!(MAX_ASYNC_QUEUE_DEPTH <= u128::BITS as usize);

#[cfg(any(target_os = "linux", windows))]
pub(super) struct AsyncSlots {
    free: [u8; MAX_ASYNC_QUEUE_DEPTH],
    num_free: usize,
    queue_depth: usize,
    in_flight_mask: u128,
    slot_to_operation: [usize; MAX_ASYNC_QUEUE_DEPTH],
    slot_bytes: usize,
}

#[cfg(any(target_os = "linux", windows))]
impl AsyncSlots {
    pub(super) fn new(queue_depth: usize, slot_bytes: usize) -> Self {
        debug_assert!(queue_depth <= MAX_ASYNC_QUEUE_DEPTH);
        Self {
            free: std::array::from_fn(|index| index as u8),
            num_free: queue_depth,
            queue_depth,
            in_flight_mask: 0,
            slot_to_operation: [0; MAX_ASYNC_QUEUE_DEPTH],
            slot_bytes,
        }
    }

    #[inline]
    pub(super) fn take(&mut self, operation_index: usize) -> usize {
        debug_assert!(self.num_free > 0);
        self.num_free -= 1;
        let slot = self.free[self.num_free] as usize;
        self.in_flight_mask |= 1u128 << slot;
        self.slot_to_operation[slot] = operation_index;
        slot
    }

    #[inline]
    pub(super) const fn is_in_flight(&self, slot: usize) -> bool {
        slot < self.queue_depth && (self.in_flight_mask & (1u128 << slot)) != 0
    }

    #[inline]
    pub(super) fn release(&mut self, slot: usize) {
        debug_assert!(self.is_in_flight(slot));
        self.in_flight_mask &= !(1u128 << slot);
        self.free[self.num_free] = slot as u8;
        self.num_free += 1;
    }

    /// Scatter a completed async slot into `destinations` if `bytes_read` covers all spans in
    /// the operation, otherwise push the operation index onto `fallback`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn finish<F: Borrow<OpenedShardFile>>(
        &mut self,
        slot: usize,
        bytes_read: Option<usize>,
        buffer_base: *const u8,
        files: &[F],
        file_index_base: usize,
        operations: &[ReadOperation],
        spans: &[ReadSpan],
        destinations: &mut [&mut [u8]],
        fallback: &mut Vec<usize>,
    ) {
        let operation_index = self.slot_to_operation[slot];
        let operation = operations[operation_index];
        let operation_spans = &spans[operation.span_start..operation.span_end];
        let needed_end = operation.needed_end;
        let file = files[operation.file_index as usize - file_index_base].borrow();
        let valid_limit = usize::try_from(
            file.fingerprint()
                .size_bytes
                .saturating_sub(operation.aligned_start),
        )
        .unwrap_or(usize::MAX);
        if let Some(got) = bytes_read
            && got.min(valid_limit) >= needed_end
        {
            // SAFETY: Completion arrived for `slot`, so this slice is exclusively readable on the
            // caller thread and `needed_end <= operation.aligned_bytes <= self.slot_bytes`.
            let source = unsafe {
                std::slice::from_raw_parts(buffer_base.add(slot * self.slot_bytes), needed_end)
            };
            for span in operation_spans {
                let relative = (span.offset - operation.aligned_start) as usize;
                destinations[span.destination_index as usize]
                    [span.destination_offset..span.destination_offset + span.size_bytes]
                    .copy_from_slice(&source[relative..relative + span.size_bytes]);
            }
        } else {
            fallback.push(operation_index);
        }
        self.release(slot);
    }
}

#[cfg(any(target_os = "linux", windows))]
pub(super) fn partition_operations<F: Borrow<OpenedShardFile>>(
    operations: &[ReadOperation],
    files: &[F],
    file_index_base: usize,
    slot_bytes: usize,
    mut is_eligible: impl FnMut(&ReadOperation, &OpenedShardFile) -> bool,
) -> (Vec<usize>, Vec<usize>) {
    let mut eligible = Vec::with_capacity(operations.len());
    let mut fallback = Vec::new();
    for (index, operation) in operations.iter().enumerate() {
        let file = files[operation.file_index as usize - file_index_base].borrow();
        if operation.aligned_bytes <= slot_bytes && file.is_direct() && is_eligible(operation, file)
        {
            eligible.push(index);
        } else {
            fallback.push(index);
        }
    }
    (eligible, fallback)
}
