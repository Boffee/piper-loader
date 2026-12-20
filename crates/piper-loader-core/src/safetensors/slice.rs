use std::path::PathBuf;
use std::sync::Arc;

use super::DType;
use super::layout::{
    FileSegment, SliceLayout, add_u64, checked_prod_u64, coalesce_segments, mul_u64, normalize_dim,
    slice_segments_contiguous, to_usize,
};
use crate::error::{LoaderError, Result};

/// Handle-free byte-layout descriptor pointing into one or more indexed checkpoint files.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSlice {
    pub segments: Arc<[FileSegment]>,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSlice {
    fn first_segment(&self) -> Result<&FileSegment> {
        self.segments
            .first()
            .ok_or_else(|| LoaderError::InvalidArgument("empty TensorSlice segments".into()))
    }

    /// Starting byte offset of this slice's first span.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.segments
            .first()
            .map_or(0, |seg| seg.layout.first_offset())
    }

    /// Whether this slice maps to a single contiguous byte range in one file.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        matches!(self.segments.as_ref(), [only] if only.layout.is_contiguous())
    }

    /// Unique backing file paths referenced by this slice in segment order.
    #[must_use]
    pub fn files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::with_capacity(self.segments.len());
        for seg in self.segments.iter() {
            if !out.contains(&seg.fp.path) {
                out.push(seg.fp.path.clone());
            }
        }
        out
    }

    /// Logical element count across all dimensions.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    fn with_segments(&self, segments: Arc<[FileSegment]>, nbytes: u64, shape: Vec<usize>) -> Self {
        Self {
            segments,
            nbytes,
            dtype: self.dtype,
            shape,
        }
    }

    fn with_empty(&self, fallback_offset: u64, shape: Vec<usize>) -> Result<Self> {
        let first = self.first_segment()?;
        Ok(self.with_segments(
            Arc::from([FileSegment {
                fp: Arc::clone(&first.fp),
                layout: SliceLayout::Contiguous {
                    offset: fallback_offset,
                },
                nbytes: 0,
            }]),
            0,
            shape,
        ))
    }

    /// Zero-read concatenation of slices along `dim=0` across one or more checkpoint files.
    pub fn cat(parts: &[&TensorSlice], dim: isize) -> Result<Self> {
        let Some(&first) = parts.first() else {
            return Err(LoaderError::InvalidArgument(
                "TensorSlice::cat requires a non-empty sequence of slices".into(),
            ));
        };
        let d = normalize_dim(dim, first.shape.len())?;
        if d != 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "TensorSlice::cat only supports dim=0; got dim={dim}"
            )));
        }
        let first_seg = first.first_segment()?;
        let tail = &first.shape[1..];
        let mut total_dim0 = 0usize;
        let mut total_nbytes = 0u64;
        let mut raw_segs: Vec<FileSegment> = Vec::with_capacity(parts.len());
        for (idx, &sl) in parts.iter().enumerate() {
            if sl.dtype != first.dtype {
                return Err(LoaderError::InvalidArgument(format!(
                    "TensorSlice::cat entry {idx} dtype {:?} != entry 0 dtype {:?}",
                    sl.dtype, first.dtype
                )));
            }
            if sl.shape.len() != first.shape.len() || sl.shape[1..] != *tail {
                return Err(LoaderError::InvalidArgument(format!(
                    "TensorSlice::cat entry {idx} shape {:?} incompatible with entry 0 shape {:?}",
                    sl.shape, first.shape
                )));
            }
            if sl.segments.is_empty() {
                return Err(LoaderError::InvalidArgument(
                    "empty TensorSlice segments".into(),
                ));
            }
            total_dim0 = total_dim0.checked_add(sl.shape[0]).ok_or_else(|| {
                LoaderError::InvalidArgument("concatenated dim0 size overflowed".into())
            })?;
            if total_dim0 as u64 > i64::MAX as u64 {
                return Err(LoaderError::InvalidArgument(
                    "concatenated dim0 size exceeds i64::MAX".into(),
                ));
            }
            total_nbytes = add_u64(total_nbytes, sl.nbytes)?;
            raw_segs.extend(sl.segments.iter().cloned());
        }
        let mut out_shape = Vec::with_capacity(first.shape.len());
        out_shape.push(total_dim0);
        out_shape.extend_from_slice(tail);
        let segs = coalesce_segments(raw_segs, Arc::clone(&first_seg.fp), first.offset());
        Ok(Self {
            segments: segs,
            nbytes: total_nbytes,
            dtype: first.dtype,
            shape: out_shape,
        })
    }

    /// Metadata-only reshape preserving exact physical bytes (supports one `-1` dim).
    pub fn reshape(&self, new_shape: &[isize]) -> Result<Self> {
        let total = checked_prod_u64(&self.shape)?;
        let mut infer_idx: Option<usize> = None;
        let mut known_prod: u64 = 1;
        let mut resolved = Vec::with_capacity(new_shape.len());

        for (idx, &d) in new_shape.iter().enumerate() {
            if d < -1 {
                return Err(LoaderError::InvalidArgument(format!(
                    "invalid reshape dimension {d} at axis {idx}"
                )));
            }
            if d == -1 {
                if infer_idx.is_some() {
                    return Err(LoaderError::InvalidArgument(
                        "reshape allows at most one inferred (-1) dimension".into(),
                    ));
                }
                infer_idx = Some(idx);
                resolved.push(0);
            } else {
                let dim = usize::try_from(d).map_err(|_| {
                    LoaderError::InvalidArgument("reshape dimension overflowed usize".into())
                })?;
                known_prod = mul_u64(known_prod, dim as u64)?;
                resolved.push(dim);
            }
        }

        if let Some(idx) = infer_idx {
            if known_prod == 0 {
                return Err(LoaderError::InvalidArgument(
                    "cannot infer -1 reshape dimension when another dimension is 0".into(),
                ));
            }
            if !total.is_multiple_of(known_prod) {
                return Err(LoaderError::InvalidArgument(format!(
                    "cannot reshape tensor of {total} elements into shape {new_shape:?}"
                )));
            }
            resolved[idx] = to_usize(total / known_prod)?;
        } else if known_prod != total {
            return Err(LoaderError::InvalidArgument(format!(
                "cannot reshape tensor of {total} elements into shape {new_shape:?}"
            )));
        }

        Ok(self.with_segments(Arc::clone(&self.segments), self.nbytes, resolved))
    }

    /// Zero-read narrow along `dim` (`[start .. start + len]`, supporting negative dims).
    pub fn narrow(&self, dim: isize, start: usize, len: usize) -> Result<Self> {
        let d = normalize_dim(dim, self.shape.len())?;
        let dim_size = self.shape[d];
        let end = start
            .checked_add(len)
            .ok_or_else(|| LoaderError::InvalidArgument("narrow start + len overflowed".into()))?;
        if end > dim_size {
            return Err(LoaderError::InvalidArgument(format!(
                "narrow(dim={dim}, start={start}, length={len}) out of bounds for dim {d} size {dim_size}"
            )));
        }
        let mut new_shape = self.shape.clone();
        new_shape[d] = len;
        if start == 0 && len == dim_size && self.nbytes > 0 {
            return Ok(self.clone());
        }

        let outer = checked_prod_u64(&self.shape[..d])?;
        let inner = checked_prod_u64(&self.shape[d + 1..])?;
        if outer == 0 || len == 0 || inner == 0 {
            let off = match self.segments.as_ref() {
                [only] if outer > 0 => match only.layout {
                    SliceLayout::Contiguous { offset } => {
                        let eb = self.dtype.elem_bytes() as u64;
                        add_u64(offset, mul_u64(mul_u64(start as u64, inner)?, eb)?)?
                    }
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(off, new_shape);
        }
        if outer == 1 {
            self.slice_contiguous_elems(to_usize(mul_u64(start as u64, inner)?)?, new_shape)
        } else {
            self.slice_strided_elems(
                to_usize(mul_u64(start as u64, inner)?)?,
                to_usize(mul_u64(len as u64, inner)?)?,
                to_usize(mul_u64(dim_size as u64, inner)?)?,
                to_usize(outer)?,
                new_shape,
            )
        }
    }

    /// Split along `dim` into slices whose sizes sum to `shape[dim]`.
    pub fn split(&self, sizes: &[usize], dim: isize) -> Result<Vec<Self>> {
        let d = normalize_dim(dim, self.shape.len())?;
        let dim_size = self.shape[d];
        let sum: usize = sizes
            .iter()
            .try_fold(0usize, |acc, &s| acc.checked_add(s))
            .ok_or_else(|| LoaderError::InvalidArgument("split sizes overflowed".into()))?;
        if sum != dim_size {
            return Err(LoaderError::InvalidArgument(format!(
                "split sizes sum ({sum}) does not match dim {d} size ({dim_size})"
            )));
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut cursor = 0usize;
        for &sz in sizes {
            out.push(self.narrow(d as isize, cursor, sz)?);
            cursor += sz;
        }
        Ok(out)
    }

    /// Slice a contiguous flattened C-order element span (`piper_kernels.weights.SlotSpan`).
    pub fn slice_contiguous_elems(&self, offset_elems: usize, shape: Vec<usize>) -> Result<Self> {
        let total = checked_prod_u64(&self.shape)?;
        let len_elems = checked_prod_u64(&shape)?;
        let end_elems = add_u64(offset_elems as u64, len_elems)?;
        if end_elems > total {
            return Err(LoaderError::InvalidArgument(format!(
                "contiguous element span [{offset_elems}, {end_elems}) exceeds tensor numel {total}"
            )));
        }
        let first = self.first_segment()?;
        let eb = self.dtype.elem_bytes() as u64;
        let start_b = mul_u64(offset_elems as u64, eb)?;
        let len_b = mul_u64(len_elems, eb)?;
        if len_b == 0 {
            let off = match self.segments.as_ref() {
                [only] => match only.layout {
                    SliceLayout::Contiguous { offset } => add_u64(offset, start_b)?,
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(off, shape);
        }
        let raw = slice_segments_contiguous(&self.segments, start_b, len_b)?;
        let merged = coalesce_segments(raw, Arc::clone(&first.fp), self.offset());
        Ok(self.with_segments(merged, len_b, shape))
    }

    /// Slice a regular 2-D strided flattened C-order element span (`StridedSlotSpan`).
    pub fn slice_strided_elems(
        &self,
        offset_elems: usize,
        chunk_elems: usize,
        stride_elems: usize,
        num_chunks: usize,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let total = checked_prod_u64(&self.shape)?;
        let shape_elems = checked_prod_u64(&shape)?;
        let span_elems = mul_u64(chunk_elems as u64, num_chunks as u64)?;
        if shape_elems != span_elems {
            return Err(LoaderError::InvalidArgument(format!(
                "strided span elements ({span_elems}) do not match shape {shape:?} ({shape_elems})"
            )));
        }
        if num_chunks > 1 && chunk_elems > 0 && stride_elems < chunk_elems {
            return Err(LoaderError::InvalidArgument(format!(
                "strided slice stride ({stride_elems}) must be >= chunk ({chunk_elems})"
            )));
        }
        let off_u64 = offset_elems as u64;
        if num_chunks > 0 && chunk_elems > 0 {
            let first_end = add_u64(off_u64, chunk_elems as u64)?;
            let last_start = add_u64(
                off_u64,
                mul_u64((num_chunks - 1) as u64, stride_elems as u64)?,
            )?;
            let last_end = add_u64(last_start, chunk_elems as u64)?;
            if first_end > total || last_end > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "strided element span exceeds tensor numel {total}"
                )));
            }
        } else if off_u64 > total {
            return Err(LoaderError::InvalidArgument(format!(
                "strided element offset {offset_elems} exceeds tensor numel {total}"
            )));
        }

        let first = self.first_segment()?;
        let eb = self.dtype.elem_bytes() as u64;
        let new_nbytes = mul_u64(span_elems, eb)?;
        let off_b = mul_u64(off_u64, eb)?;
        if new_nbytes == 0 {
            let off = match self.segments.as_ref() {
                [only] if num_chunks > 0 => match only.layout {
                    SliceLayout::Contiguous { offset } => add_u64(offset, off_b)?,
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(off, shape);
        }

        let chunk_b_u64 = mul_u64(chunk_elems as u64, eb)?;
        let chunk_b = to_usize(chunk_b_u64)?;
        let stride_b = mul_u64(stride_elems as u64, eb)?;
        if let [only] = self.segments.as_ref() {
            let layout = match &only.layout {
                SliceLayout::Contiguous { offset } => {
                    SliceLayout::strided_2d(add_u64(*offset, off_b)?, chunk_b, stride_b, num_chunks)
                }
                SliceLayout::Strided2D {
                    offset: base_off,
                    chunk_bytes: base_chunk,
                    stride_bytes: base_stride,
                    num_chunks: base_num,
                } if num_chunks == *base_num
                    && stride_b == *base_chunk as u64
                    && add_u64(off_b, chunk_b_u64)? <= *base_chunk as u64 =>
                {
                    SliceLayout::strided_2d(
                        add_u64(*base_off, off_b)?,
                        chunk_b,
                        *base_stride,
                        num_chunks,
                    )
                }
                _ => {
                    return Err(LoaderError::InvalidArgument(format!(
                        "cannot strided-slice non-contiguous slice whose shape {:?} does not align with its chunks",
                        self.shape
                    )));
                }
            };
            let seg = FileSegment {
                fp: Arc::clone(&only.fp),
                layout,
                nbytes: new_nbytes,
            };
            return Ok(self.with_segments(Arc::from([seg]), new_nbytes, shape));
        }

        let total_b = mul_u64(total, eb)?;
        let aligned_segments = stride_b > 0
            && add_u64(off_b, chunk_b_u64)? <= stride_b
            && mul_u64(num_chunks as u64, stride_b)? == total_b
            && self.segments.iter().all(|s| match &s.layout {
                SliceLayout::Contiguous { .. } => s.nbytes.is_multiple_of(stride_b),
                SliceLayout::Strided2D { chunk_bytes, .. } => *chunk_bytes as u64 == stride_b,
                SliceLayout::Gather { .. } => false,
            });
        let raw_segs = if aligned_segments {
            let mut out = Vec::with_capacity(self.segments.len());
            for seg in self.segments.iter() {
                let (layout, seg_chunks) = match &seg.layout {
                    SliceLayout::Contiguous { offset: base } => {
                        let c = to_usize(seg.nbytes / stride_b)?;
                        (
                            SliceLayout::strided_2d(add_u64(*base, off_b)?, chunk_b, stride_b, c),
                            c,
                        )
                    }
                    SliceLayout::Strided2D {
                        offset: base,
                        stride_bytes: base_stride,
                        num_chunks: c,
                        ..
                    } => (
                        SliceLayout::strided_2d(add_u64(*base, off_b)?, chunk_b, *base_stride, *c),
                        *c,
                    ),
                    SliceLayout::Gather { .. } => unreachable!(),
                };
                out.push(FileSegment {
                    fp: Arc::clone(&seg.fp),
                    layout,
                    nbytes: mul_u64(seg_chunks as u64, chunk_b_u64)?,
                });
            }
            out
        } else {
            let mut out = Vec::new();
            for i in 0..num_chunks {
                let c_start = add_u64(off_b, mul_u64(i as u64, stride_b)?)?;
                out.extend(slice_segments_contiguous(
                    &self.segments,
                    c_start,
                    chunk_b_u64,
                )?);
            }
            out
        };
        let merged = coalesce_segments(raw_segs, Arc::clone(&first.fp), self.offset());
        Ok(self.with_segments(merged, new_nbytes, shape))
    }

    /// Slice variable-length flattened C-order element spans (`GatherSlotSpan`).
    pub fn slice_gather_elems(
        &self,
        offsets_elems: &[i64],
        lengths_elems: &[i64],
        shape: Vec<usize>,
    ) -> Result<Self> {
        if offsets_elems.len() != lengths_elems.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "gather offsets length ({}) != lengths length ({})",
                offsets_elems.len(),
                lengths_elems.len()
            )));
        }
        let total = checked_prod_u64(&self.shape)?;
        let shape_elems = checked_prod_u64(&shape)?;
        let eb = self.dtype.elem_bytes() as u64;

        let mut sum_elems = 0u64;
        let mut validated = Vec::with_capacity(offsets_elems.len());
        for (&off, &len) in offsets_elems.iter().zip(lengths_elems) {
            if off < 0 || len < 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span must have non-negative offset and length; got ({off}, {len})"
                )));
            }
            let (off_u, len_u) = (off as u64, len as u64);
            if add_u64(off_u, len_u)? > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span [{off_u}, {}) exceeds tensor numel {total}",
                    off_u + len_u
                )));
            }
            sum_elems = add_u64(sum_elems, len_u)?;
            if len_u > 0 {
                validated.push((mul_u64(off_u, eb)?, mul_u64(len_u, eb)?));
            }
        }
        if sum_elems != shape_elems {
            return Err(LoaderError::InvalidArgument(format!(
                "gather total elements ({sum_elems}) do not match shape {shape:?} ({shape_elems})"
            )));
        }
        let first = self.first_segment()?;
        let new_nbytes = mul_u64(sum_elems, eb)?;
        if new_nbytes == 0 {
            return self.with_empty(self.offset(), shape);
        }
        if let [only] = self.segments.as_ref() {
            let SliceLayout::Contiguous { offset } = only.layout else {
                return Err(LoaderError::InvalidArgument(
                    "slice_gather_elems requires a contiguous base slice".into(),
                ));
            };
            let mut raw_spans = Vec::with_capacity(validated.len());
            for (off_b, len_b) in validated {
                raw_spans.push((add_u64(offset, off_b)?, to_usize(len_b)?));
            }
            let seg = FileSegment {
                fp: Arc::clone(&only.fp),
                layout: SliceLayout::gather(offset, raw_spans),
                nbytes: new_nbytes,
            };
            return Ok(self.with_segments(Arc::from([seg]), new_nbytes, shape));
        }
        let mut raw = Vec::new();
        for (off_b, len_b) in validated {
            raw.extend(slice_segments_contiguous(&self.segments, off_b, len_b)?);
        }
        let merged = coalesce_segments(raw, Arc::clone(&first.fp), self.offset());
        Ok(self.with_segments(merged, new_nbytes, shape))
    }
}
