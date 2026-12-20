use crate::error::{LoaderError, Result};
use crate::io_pool::SendMutPtr;
use crate::safetensors::{FileFingerprint, SliceLayout};

/// Coalescing window & gap ceilings for all positional reads: keeps each worker's
/// aligned bounce buffer under `IoPool`'s 1 MiB retention cap and allows high
/// multi-worker parallelism even within a 4 MiB GPU `IoBufferRing` slot.
pub(super) const WINDOW_BYTES: usize = 512 * 1024;
const MAX_GAP_BYTES: u64 = 64 * 1024;

#[derive(Clone, Copy)]
pub(super) struct ScatterSpan {
    pub(super) file_idx: u32,
    pub(super) file_offset: u64,
    pub(super) dst_offset: usize,
    pub(super) len: usize,
}

pub(super) struct ScatterWindow {
    pub(super) file_idx: u32,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) span_start: usize,
    pub(super) span_end: usize,
}

/// Reject overlapping `[start..end)` destination ranges before parallel or GPU writes.
pub(crate) fn check_disjoint_ranges(ranges: &mut [(usize, usize)], label: &str) -> Result<()> {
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
pub(super) const fn align_down_u64(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    value & !(align - 1)
}

#[inline]
pub(super) fn can_coalesce_span(win_start: u64, win_end: u64, off: u64, end: u64) -> bool {
    off >= win_start
        && off <= win_end.saturating_add(MAX_GAP_BYTES)
        && end.max(win_end) - win_start <= WINDOW_BYTES as u64
}

fn push_chunked_span(
    spans: &mut Vec<ScatterSpan>,
    file_idx: u32,
    mut file_offset: u64,
    mut dst_offset: usize,
    mut rem: usize,
) {
    while rem > 0 {
        let take = rem.min(WINDOW_BYTES);
        spans.push(ScatterSpan {
            file_idx,
            file_offset,
            dst_offset,
            len: take,
        });
        file_offset += take as u64;
        dst_offset += take;
        rem -= take;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn expand_layout_range(
    fp: &FileFingerprint,
    layout: &SliceLayout,
    start_byte: usize,
    dst_offset: usize,
    len: usize,
    require_full: bool,
    file_idx: u32,
    spans: &mut Vec<ScatterSpan>,
) -> Result<()> {
    let end_byte = start_byte.checked_add(len).ok_or_else(|| {
        LoaderError::InvalidArgument("layout read range start + len overflowed".into())
    })?;
    match layout {
        SliceLayout::Contiguous { offset } => {
            let off = offset.checked_add(start_byte as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("contiguous layout offset overflowed".into())
            })?;
            if len == 0 {
                return Ok(());
            }
            let end = off.checked_add(len as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("read offset + length overflowed".into())
            })?;
            if end > fp.len {
                return Err(LoaderError::Checkpoint(format!(
                    "read range [{off}, {end}) exceeds file length {}",
                    fp.len
                )));
            }
            push_chunked_span(spans, file_idx, off, dst_offset, len);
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
            if (require_full && len != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "strided layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if len == 0 {
                return Ok(());
            }
            let first_end = offset.checked_add(*chunk_bytes as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("strided layout range overflowed".into())
            })?;
            let last_end = ((*num_chunks - 1) as u64)
                .checked_mul(*stride_bytes)
                .and_then(|d| offset.checked_add(d))
                .and_then(|o| o.checked_add(*chunk_bytes as u64))
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("strided layout end overflowed".into())
                })?;
            if first_end > fp.len || last_end > fp.len {
                return Err(LoaderError::Checkpoint(format!(
                    "strided read end ({}) exceeds file length {}",
                    first_end.max(last_end),
                    fp.len
                )));
            }
            let (mut rem, mut chunk_idx, mut in_chunk, mut cur_dst) = (
                len,
                start_byte / *chunk_bytes,
                start_byte % *chunk_bytes,
                dst_offset,
            );
            while rem > 0 {
                let take = (*chunk_bytes - in_chunk).min(rem);
                let off = *offset + (chunk_idx as u64) * *stride_bytes + in_chunk as u64;
                push_chunked_span(spans, file_idx, off, cur_dst, take);
                cur_dst += take;
                rem -= take;
                chunk_idx += 1;
                in_chunk = 0;
            }
            Ok(())
        }
        SliceLayout::Gather { spans: gspans } => {
            let mut total = 0usize;
            for &(off, slen) in gspans.iter() {
                total = total.checked_add(slen).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather layout byte size overflowed".into())
                })?;
                let end = off.checked_add(slen as u64).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather span offset overflowed".into())
                })?;
                if end > fp.len {
                    return Err(LoaderError::Checkpoint(format!(
                        "gather read range [{off}, {end}) exceeds file length {}",
                        fp.len
                    )));
                }
            }
            if (require_full && len != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if len == 0 {
                return Ok(());
            }
            let (mut pos, mut cur_dst) = (0usize, dst_offset);
            for &(off, slen) in gspans.iter() {
                let sp_end = pos + slen;
                if sp_end > start_byte && pos < end_byte {
                    let lo = start_byte.max(pos);
                    let hi = end_byte.min(sp_end);
                    let take = hi - lo;
                    push_chunked_span(spans, file_idx, off + (lo - pos) as u64, cur_dst, take);
                    cur_dst += take;
                }
                pos = sp_end;
                if pos >= end_byte {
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
    win_start: u64,
    w_spans: &[ScatterSpan],
    base_ptr: SendMutPtr,
) {
    for sp in w_spans {
        let rel = skip + (sp.file_offset - win_start) as usize;
        // SAFETY: `sp` lies in bounds of `dst`, is strictly disjoint from every other
        // span in this batch, and `dst` remains live until `IoPool::parallel_for` drains.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(sp.dst_offset), sp.len) };
        dst_slice.copy_from_slice(&stage[rel..rel + sp.len]);
    }
}
