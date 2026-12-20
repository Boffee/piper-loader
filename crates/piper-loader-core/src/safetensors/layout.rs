use std::sync::Arc;

use super::FileFingerprint;
use crate::error::{LoaderError, Result};

/// Physical byte-layout descriptor for reading a logical tensor slice from disk.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SliceLayout {
    /// Single contiguous byte range `[offset, offset + nbytes)`.
    Contiguous { offset: u64 },
    /// Regular 2-D strided range: `num_chunks` chunks of `chunk_bytes` each,
    /// starting at `offset + i * stride_bytes`.
    Strided2D {
        offset: u64,
        chunk_bytes: usize,
        stride_bytes: u64,
        num_chunks: usize,
    },
    /// Arbitrary ordered list of `(file_offset, byte_len)` spans concatenated in order.
    Gather { spans: Arc<[(u64, usize)]> },
}

impl SliceLayout {
    /// Construct a canonical `Strided2D` layout, collapsing empty, single-chunk,
    /// or unit-stride layouts to `Contiguous`.
    #[must_use]
    pub fn strided_2d(
        offset: u64,
        chunk_bytes: usize,
        stride_bytes: u64,
        num_chunks: usize,
    ) -> Self {
        if num_chunks <= 1 || chunk_bytes == 0 || stride_bytes == chunk_bytes as u64 {
            Self::Contiguous { offset }
        } else {
            Self::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
                num_chunks,
            }
        }
    }

    /// Construct a canonical `Gather` layout, dropping empty spans, coalescing
    /// adjacent spans, and collapsing uniform-stride or <=1-span results.
    #[must_use]
    pub fn gather(fallback_offset: u64, spans: impl IntoIterator<Item = (u64, usize)>) -> Self {
        let mut merged: Vec<(u64, usize)> = Vec::new();
        for (off, len) in spans {
            if len == 0 {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && last.0.checked_add(last.1 as u64) == Some(off)
                && let Some(new_len) = last.1.checked_add(len)
            {
                last.1 = new_len;
                continue;
            }
            merged.push((off, len));
        }
        match merged.as_slice() {
            [] => Self::Contiguous {
                offset: fallback_offset,
            },
            &[(offset, _)] => Self::Contiguous { offset },
            &[(first_off, chunk), (second_off, _), ..] => {
                if let Some(stride) = second_off.checked_sub(first_off)
                    && merged.iter().enumerate().all(|(i, &(off, len))| {
                        len == chunk
                            && (i as u64)
                                .checked_mul(stride)
                                .and_then(|d| first_off.checked_add(d))
                                == Some(off)
                    })
                {
                    return Self::strided_2d(first_off, chunk, stride, merged.len());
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
            Self::Gather { spans } => spans.first().map_or(0, |&(off, _)| off),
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

pub(super) fn mul_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| LoaderError::InvalidArgument("slice arithmetic overflowed".into()))
}

pub(super) fn to_usize(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| LoaderError::InvalidArgument("slice size exceeds usize".into()))
}

pub(super) fn checked_prod_u64(dims: &[usize]) -> Result<u64> {
    dims.iter().try_fold(1u64, |acc, &d| mul_u64(acc, d as u64))
}

pub(super) fn normalize_dim(dim: isize, ndim: usize) -> Result<usize> {
    if ndim == 0 {
        return Err(LoaderError::InvalidArgument(
            "cannot slice a 0-D scalar tensor".into(),
        ));
    }
    let ndim_i = isize::try_from(ndim)
        .map_err(|_| LoaderError::InvalidArgument("tensor rank overflowed".into()))?;
    if dim < -ndim_i || dim >= ndim_i {
        return Err(LoaderError::InvalidArgument(format!(
            "dimension out of range (expected to be in range of [-{ndim}, {}], but got {dim})",
            ndim - 1
        )));
    }
    Ok(if dim < 0 {
        (dim + ndim_i) as usize
    } else {
        dim as usize
    })
}

/// One physical file segment inside a concatenated [`super::TensorSlice`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileSegment {
    pub fp: Arc<FileFingerprint>,
    pub layout: SliceLayout,
    pub nbytes: u64,
}

pub(super) fn coalesce_segments(
    segs: Vec<FileSegment>,
    fallback_fp: Arc<FileFingerprint>,
    fallback_offset: u64,
) -> Arc<[FileSegment]> {
    let mut merged: Vec<FileSegment> = Vec::with_capacity(segs.len());
    for seg in segs {
        if seg.nbytes == 0 {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.fp == seg.fp
            && let (
                SliceLayout::Contiguous { offset: last_off },
                SliceLayout::Contiguous { offset: seg_off },
            ) = (&last.layout, &seg.layout)
            && last_off.checked_add(last.nbytes) == Some(*seg_off)
            && let Some(new_len) = last.nbytes.checked_add(seg.nbytes)
        {
            last.nbytes = new_len;
            continue;
        }
        merged.push(seg);
    }
    if merged.is_empty() {
        Arc::from([FileSegment {
            fp: fallback_fp,
            layout: SliceLayout::Contiguous {
                offset: fallback_offset,
            },
            nbytes: 0,
        }])
    } else {
        Arc::from(merged)
    }
}

fn slice_single_layout_contiguous(
    layout: &SliceLayout,
    start_b: u64,
    len_b: u64,
) -> Result<SliceLayout> {
    match layout {
        SliceLayout::Contiguous { offset } => Ok(SliceLayout::Contiguous {
            offset: add_u64(*offset, start_b)?,
        }),
        SliceLayout::Strided2D {
            offset,
            chunk_bytes,
            stride_bytes,
            ..
        } => {
            if len_b == 0 {
                Ok(SliceLayout::Contiguous { offset: *offset })
            } else {
                let cb = *chunk_bytes as u64;
                if cb == 0 || !start_b.is_multiple_of(cb) || !len_b.is_multiple_of(cb) {
                    return Err(LoaderError::InvalidArgument(
                        "cannot slice across non-contiguous strided chunk boundaries".into(),
                    ));
                }
                let new_off = add_u64(*offset, mul_u64(start_b / cb, *stride_bytes)?)?;
                Ok(SliceLayout::strided_2d(
                    new_off,
                    *chunk_bytes,
                    *stride_bytes,
                    to_usize(len_b / cb)?,
                ))
            }
        }
        SliceLayout::Gather { spans } => {
            if len_b == 0 {
                Ok(SliceLayout::Contiguous {
                    offset: layout.first_offset(),
                })
            } else {
                let mut pos = 0u64;
                let end_b = add_u64(start_b, len_b)?;
                let mut out = Vec::new();
                for &(sp_off, sp_len) in spans.iter() {
                    let sp_end = add_u64(pos, sp_len as u64)?;
                    if sp_end > start_b && pos < end_b {
                        let lo = start_b.max(pos);
                        let hi = end_b.min(sp_end);
                        out.push((add_u64(sp_off, lo - pos)?, to_usize(hi - lo)?));
                    }
                    pos = sp_end;
                }
                Ok(SliceLayout::gather(layout.first_offset(), out))
            }
        }
    }
}

pub(super) fn slice_segments_contiguous(
    segs: &[FileSegment],
    start_b: u64,
    len_b: u64,
) -> Result<Vec<FileSegment>> {
    if len_b == 0 {
        return Ok(Vec::new());
    }
    let end_b = add_u64(start_b, len_b)?;
    let mut pos = 0u64;
    let mut out = Vec::new();
    for seg in segs {
        let seg_end = add_u64(pos, seg.nbytes)?;
        if seg_end > start_b && pos < end_b {
            let lo = start_b.max(pos);
            let hi = end_b.min(seg_end);
            let take_b = hi - lo;
            out.push(FileSegment {
                fp: Arc::clone(&seg.fp),
                layout: slice_single_layout_contiguous(&seg.layout, lo - pos, take_b)?,
                nbytes: take_b,
            });
        }
        pos = seg_end;
        if pos >= end_b {
            break;
        }
    }
    Ok(out)
}
