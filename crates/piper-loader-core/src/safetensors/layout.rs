use std::sync::Arc;

use super::FileFingerprint;
use crate::error::{LoaderError, Result};

/// Physical byte-layout descriptor for reading a logical tensor slice from disk.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SliceLayout {
    /// Single contiguous byte range `[offset, offset + nbytes)`.
    Contiguous { offset: u64 },
    /// Regular 2-D strided range: `num_runs` runs of `run_bytes` each,
    /// starting at `offset + i * stride_bytes`.
    Strided2D {
        offset: u64,
        run_bytes: usize,
        stride_bytes: u64,
        num_runs: usize,
    },
    /// Arbitrary ordered list of `(file_offset, byte_len)` spans concatenated in order.
    Gather { spans: Arc<[(u64, usize)]> },
}

impl SliceLayout {
    /// Construct a canonical `Strided2D` layout, collapsing empty, single-run,
    /// or unit-stride layouts to `Contiguous`.
    #[must_use]
    pub fn build_strided_2d(
        offset: u64,
        run_bytes: usize,
        stride_bytes: u64,
        num_runs: usize,
    ) -> Self {
        if num_runs <= 1 || run_bytes == 0 || stride_bytes == run_bytes as u64 {
            Self::Contiguous { offset }
        } else {
            Self::Strided2D {
                offset,
                run_bytes,
                stride_bytes,
                num_runs,
            }
        }
    }

    /// Construct a canonical `Gather` layout, dropping empty spans, coalescing
    /// adjacent spans, and collapsing uniform-stride or <=1-span results.
    #[must_use]
    pub fn gather(spans: impl IntoIterator<Item = (u64, usize)>) -> Self {
        let mut merged: Vec<(u64, usize)> = Vec::new();
        for (offset, size_bytes) in spans {
            if size_bytes == 0 {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && last.0.checked_add(last.1 as u64) == Some(offset)
                && let Some(new_size) = last.1.checked_add(size_bytes)
            {
                last.1 = new_size;
                continue;
            }
            merged.push((offset, size_bytes));
        }
        match merged.as_slice() {
            [] => Self::Contiguous { offset: 0 },
            &[(offset, _)] => Self::Contiguous { offset },
            &[(first_offset, run), (second_offset, _), ..] => {
                if let Some(stride) = second_offset.checked_sub(first_offset)
                    && stride >= run as u64
                    && merged.iter().enumerate().all(|(index, &(offset, size))| {
                        size == run
                            && (index as u64)
                                .checked_mul(stride)
                                .and_then(|delta| first_offset.checked_add(delta))
                                == Some(offset)
                    })
                {
                    return Self::build_strided_2d(first_offset, run, stride, merged.len());
                }
                Self::Gather {
                    spans: Arc::from(merged),
                }
            }
        }
    }

    /// Starting byte offset of the first span (or `0` for an empty gather).
    #[must_use]
    pub fn first_offset(&self) -> u64 {
        match self {
            Self::Contiguous { offset } | Self::Strided2D { offset, .. } => *offset,
            Self::Gather { spans } => spans.first().map_or(0, |&(offset, _)| offset),
        }
    }

    /// Whether this layout reads a single contiguous byte range on disk.
    #[must_use]
    pub const fn is_contiguous(&self) -> bool {
        matches!(self, Self::Contiguous { .. })
    }
}

pub(super) fn add_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| LoaderError::InvalidArgument("slice arithmetic overflowed".into()))
}

pub(super) fn multiply_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| LoaderError::InvalidArgument("slice arithmetic overflowed".into()))
}

pub(super) fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| LoaderError::InvalidArgument("slice size exceeds usize".into()))
}

pub(super) fn compute_product_u64(dims: &[usize]) -> Result<u64> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1u64, |accumulator, &dim| {
        multiply_u64(accumulator, dim as u64)
    })
}

pub(super) fn normalize_dim(dim: isize, ndim: usize) -> Result<usize> {
    if ndim == 0 {
        return Err(LoaderError::InvalidArgument(
            "cannot slice a 0-D scalar tensor".into(),
        ));
    }
    let ndim_signed = isize::try_from(ndim)
        .map_err(|_| LoaderError::InvalidArgument("tensor rank overflowed".into()))?;
    if dim < -ndim_signed || dim >= ndim_signed {
        return Err(LoaderError::InvalidArgument(format!(
            "Dimension out of range (expected to be in range of [-{ndim}, {}], but got {dim})",
            ndim - 1
        )));
    }
    Ok(if dim < 0 {
        (dim + ndim_signed) as usize
    } else {
        dim as usize
    })
}

/// One physical file segment inside a concatenated [`super::FileTensor`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileSegment {
    pub fingerprint: Arc<FileFingerprint>,
    pub layout: SliceLayout,
    pub nbytes: u64,
}

pub(super) fn coalesce_segments(
    segments: Vec<FileSegment>,
    fallback_fingerprint: Arc<FileFingerprint>,
) -> Arc<[FileSegment]> {
    let mut merged: Vec<FileSegment> = Vec::with_capacity(segments.len());
    for segment in segments {
        if segment.nbytes == 0 {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.fingerprint == segment.fingerprint
            && let (
                SliceLayout::Contiguous {
                    offset: last_offset,
                },
                SliceLayout::Contiguous {
                    offset: segment_offset,
                },
            ) = (&last.layout, &segment.layout)
            && last_offset.checked_add(last.nbytes) == Some(*segment_offset)
            && let Some(new_size) = last.nbytes.checked_add(segment.nbytes)
        {
            last.nbytes = new_size;
            continue;
        }
        merged.push(segment);
    }
    if merged.is_empty() {
        Arc::from([FileSegment {
            fingerprint: fallback_fingerprint,
            layout: SliceLayout::Contiguous { offset: 0 },
            nbytes: 0,
        }])
    } else {
        Arc::from(merged)
    }
}

pub(super) fn slice_single_layout_contiguous(
    layout: &SliceLayout,
    start_bytes: u64,
    size_bytes: u64,
) -> Result<SliceLayout> {
    if size_bytes == 0 {
        return Ok(SliceLayout::Contiguous { offset: 0 });
    }
    match layout {
        SliceLayout::Contiguous { offset } => Ok(SliceLayout::Contiguous {
            offset: add_u64(*offset, start_bytes)?,
        }),
        SliceLayout::Strided2D {
            offset,
            run_bytes,
            stride_bytes,
            ..
        } => {
            let run_bytes_u64 = *run_bytes as u64;
            if run_bytes_u64 == 0 {
                return Err(LoaderError::InvalidArgument(
                    "cannot slice across non-contiguous strided run boundaries".into(),
                ));
            }
            let row = start_bytes / run_bytes_u64;
            let inner_offset = start_bytes % run_bytes_u64;
            if add_u64(inner_offset, size_bytes)? <= run_bytes_u64 {
                let new_offset = add_u64(
                    add_u64(*offset, multiply_u64(row, *stride_bytes)?)?,
                    inner_offset,
                )?;
                return Ok(SliceLayout::Contiguous { offset: new_offset });
            }
            if inner_offset != 0 || !size_bytes.is_multiple_of(run_bytes_u64) {
                return Err(LoaderError::InvalidArgument(
                    "cannot slice across non-contiguous strided run boundaries".into(),
                ));
            }
            let new_offset = add_u64(*offset, multiply_u64(row, *stride_bytes)?)?;
            Ok(SliceLayout::build_strided_2d(
                new_offset,
                *run_bytes,
                *stride_bytes,
                to_usize(size_bytes / run_bytes_u64)?,
            ))
        }
        SliceLayout::Gather { spans } => {
            let mut position = 0u64;
            let end_bytes = add_u64(start_bytes, size_bytes)?;
            let mut out = Vec::new();
            for &(span_offset, span_bytes) in spans.iter() {
                let span_end = add_u64(position, span_bytes as u64)?;
                if span_end > start_bytes && position < end_bytes {
                    let overlap_start = start_bytes.max(position);
                    let overlap_end = end_bytes.min(span_end);
                    out.push((
                        add_u64(span_offset, overlap_start - position)?,
                        to_usize(overlap_end - overlap_start)?,
                    ));
                }
                position = span_end;
            }
            Ok(SliceLayout::gather(out))
        }
    }
}

pub(super) fn slice_single_layout_strided(
    layout: &SliceLayout,
    segment_offset: u64,
    run_bytes: usize,
    stride_bytes: u64,
    num_runs: usize,
    shape: &[usize],
) -> Result<SliceLayout> {
    let run_bytes_u64 = run_bytes as u64;
    match layout {
        SliceLayout::Contiguous { offset } => Ok(SliceLayout::build_strided_2d(
            add_u64(*offset, segment_offset)?,
            run_bytes,
            stride_bytes,
            num_runs,
        )),
        SliceLayout::Strided2D {
            offset: base_offset,
            run_bytes: base_run,
            stride_bytes: base_stride,
            ..
        } => {
            let base_run_u64 = *base_run as u64;
            if base_run_u64 > 0
                && stride_bytes.is_multiple_of(base_run_u64)
                && add_u64(segment_offset % base_run_u64, run_bytes_u64)? <= base_run_u64
            {
                let base_row = segment_offset / base_run_u64;
                let inner_offset = segment_offset % base_run_u64;
                let new_offset = add_u64(
                    add_u64(*base_offset, multiply_u64(base_row, *base_stride)?)?,
                    inner_offset,
                )?;
                let new_stride = multiply_u64(stride_bytes / base_run_u64, *base_stride)?;
                Ok(SliceLayout::build_strided_2d(
                    new_offset, run_bytes, new_stride, num_runs,
                ))
            } else {
                Err(LoaderError::InvalidArgument(format!(
                    "cannot strided-slice non-contiguous slice whose shape {shape:?} does not align with its runs"
                )))
            }
        }
        SliceLayout::Gather { .. } => Err(LoaderError::InvalidArgument(format!(
            "cannot strided-slice non-contiguous slice whose shape {shape:?} does not align with its runs"
        ))),
    }
}

pub(super) fn slice_segments_contiguous(
    segments: &[FileSegment],
    start_bytes: u64,
    size_bytes: u64,
) -> Result<Vec<FileSegment>> {
    if size_bytes == 0 {
        return Ok(Vec::new());
    }
    let end_bytes = add_u64(start_bytes, size_bytes)?;
    let mut position = 0u64;
    let mut out = Vec::new();
    for segment in segments {
        let segment_end = add_u64(position, segment.nbytes)?;
        if segment_end > start_bytes && position < end_bytes {
            let overlap_start = start_bytes.max(position);
            let overlap_end = end_bytes.min(segment_end);
            let take_bytes = overlap_end - overlap_start;
            out.push(FileSegment {
                fingerprint: Arc::clone(&segment.fingerprint),
                layout: slice_single_layout_contiguous(
                    &segment.layout,
                    overlap_start - position,
                    take_bytes,
                )?,
                nbytes: take_bytes,
            });
        }
        position = segment_end;
        if position >= end_bytes {
            break;
        }
    }
    Ok(out)
}
