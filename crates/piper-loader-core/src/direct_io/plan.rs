use crate::error::{LoaderError, Result};
use crate::io_pool::SendMutPointer;
use crate::safetensors::{FileFingerprint, SliceLayout};

/// Coalescing window & gap ceilings for all positional reads: keeps each worker's
/// aligned bounce buffer under `IoPool`'s 1 MiB retention cap and allows high
/// multi-worker parallelism even within a 4 MiB GPU `IoBufferRing` slot.
pub(super) const WINDOW_BYTES: usize = 512 * 1024;
const MAX_GAP_BYTES: u64 = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) struct ScatterSpan {
    pub(super) file_index: u32,
    pub(super) file_offset: u64,
    pub(super) destination_offset: usize,
    pub(super) size_bytes: usize,
}

pub(super) struct ScatterWindow {
    pub(super) file_index: u32,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) span_start: usize,
    pub(super) span_end: usize,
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
pub(super) fn can_coalesce_span(window_start: u64, window_end: u64, offset: u64, end: u64) -> bool {
    offset >= window_start
        && offset <= window_end.saturating_add(MAX_GAP_BYTES)
        && end.max(window_end) - window_start <= WINDOW_BYTES as u64
}

fn push_chunked_span(
    spans: &mut Vec<ScatterSpan>,
    file_index: u32,
    mut file_offset: u64,
    mut destination_offset: usize,
    mut remaining: usize,
) {
    while remaining > 0 {
        let take = remaining.min(WINDOW_BYTES);
        spans.push(ScatterSpan {
            file_index,
            file_offset,
            destination_offset,
            size_bytes: take,
        });
        file_offset += take as u64;
        destination_offset += take;
        remaining -= take;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expand_layout_range(
    fingerprint: &FileFingerprint,
    layout: &SliceLayout,
    start_byte: usize,
    destination_offset: usize,
    size_bytes: usize,
    require_full: bool,
    file_index: u32,
    spans: &mut Vec<ScatterSpan>,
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
            push_chunked_span(
                spans,
                file_index,
                file_offset,
                destination_offset,
                size_bytes,
            );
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
                push_chunked_span(spans, file_index, file_offset, current_destination, take);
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
                    push_chunked_span(
                        spans,
                        file_index,
                        file_offset + (overlap_start - position) as u64,
                        current_destination,
                        take,
                    );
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
pub(super) fn scatter_copy_from_window(
    stage: &[u8],
    skip: usize,
    window_start: u64,
    window_spans: &[ScatterSpan],
    base_pointer: SendMutPointer,
) {
    for span in window_spans {
        let relative = skip + (span.file_offset - window_start) as usize;
        // SAFETY: `span` lies in bounds of `destination`, is strictly disjoint from every other
        // span in this batch, and `destination` remains live until `IoPool::run_parallel` drains.
        let destination_slice = unsafe {
            std::slice::from_raw_parts_mut(
                base_pointer.0.add(span.destination_offset),
                span.size_bytes,
            )
        };
        destination_slice.copy_from_slice(&stage[relative..relative + span.size_bytes]);
    }
}
