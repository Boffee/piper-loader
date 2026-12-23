use std::path::PathBuf;
use std::sync::Arc;

use super::DType;
use super::layout::{
    FileSegment, SliceLayout, add_u64, coalesce_segments, compute_product_u64, multiply_u64,
    normalize_dim, slice_segments_contiguous, to_usize,
};
use crate::error::{LoaderError, Result};

/// Handle-free byte-layout descriptor pointing into one or more indexed checkpoint files.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileTensor {
    pub segments: Arc<[FileSegment]>,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl FileTensor {
    fn first_segment(&self) -> Result<&FileSegment> {
        self.segments
            .first()
            .ok_or_else(|| LoaderError::InvalidArgument("empty FileTensor segments".into()))
    }

    /// Starting byte offset of this tensor's first span.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.segments
            .first()
            .map_or(0, |segment| segment.layout.first_offset())
    }

    /// Whether this tensor maps to a single contiguous byte range in one file.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        matches!(self.segments.as_ref(), [only] if only.layout.is_contiguous())
    }

    /// Unique backing file paths referenced by this tensor in segment order.
    #[must_use]
    pub fn files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::with_capacity(self.segments.len());
        for segment in self.segments.iter() {
            if !out.contains(&segment.fingerprint.path) {
                out.push(segment.fingerprint.path.clone());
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
                fingerprint: Arc::clone(&first.fingerprint),
                layout: SliceLayout::Contiguous {
                    offset: fallback_offset,
                },
                nbytes: 0,
            }]),
            0,
            shape,
        ))
    }

    /// Zero-read concatenation of tensors along `dim=0` across one or more checkpoint files.
    pub fn cat(parts: &[&FileTensor], dim: isize) -> Result<Self> {
        let Some(&first) = parts.first() else {
            return Err(LoaderError::InvalidArgument(
                "FileTensor::cat requires a non-empty sequence of tensors".into(),
            ));
        };
        let axis = normalize_dim(dim, first.shape.len())?;
        if axis != 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "FileTensor::cat only supports dim=0; got dim={dim}"
            )));
        }
        let first_segment = first.first_segment()?;
        let tail = &first.shape[1..];
        let mut total_dim0 = 0usize;
        let mut total_nbytes = 0u64;
        let mut raw_segments: Vec<FileSegment> = Vec::with_capacity(parts.len());
        for (index, &part) in parts.iter().enumerate() {
            if part.dtype != first.dtype {
                return Err(LoaderError::InvalidArgument(format!(
                    "FileTensor::cat entry {index} dtype {:?} != entry 0 dtype {:?}",
                    part.dtype, first.dtype
                )));
            }
            if part.shape.len() != first.shape.len() || part.shape[1..] != *tail {
                return Err(LoaderError::InvalidArgument(format!(
                    "FileTensor::cat entry {index} shape {:?} incompatible with entry 0 shape {:?}",
                    part.shape, first.shape
                )));
            }
            if part.segments.is_empty() {
                return Err(LoaderError::InvalidArgument(
                    "empty FileTensor segments".into(),
                ));
            }
            total_dim0 = total_dim0.checked_add(part.shape[0]).ok_or_else(|| {
                LoaderError::InvalidArgument("concatenated dim0 size overflowed".into())
            })?;
            if total_dim0 as u64 > i64::MAX as u64 {
                return Err(LoaderError::InvalidArgument(
                    "concatenated dim0 size exceeds i64::MAX".into(),
                ));
            }
            total_nbytes = add_u64(total_nbytes, part.nbytes)?;
            raw_segments.extend(part.segments.iter().cloned());
        }
        let mut out_shape = Vec::with_capacity(first.shape.len());
        out_shape.push(total_dim0);
        out_shape.extend_from_slice(tail);
        let segments = coalesce_segments(
            raw_segments,
            Arc::clone(&first_segment.fingerprint),
            first.offset(),
        );
        Ok(Self {
            segments,
            nbytes: total_nbytes,
            dtype: first.dtype,
            shape: out_shape,
        })
    }

    /// Metadata-only reshape preserving exact physical bytes (supports one `-1` dim).
    pub fn reshape(&self, new_shape: &[isize]) -> Result<Self> {
        let total = compute_product_u64(&self.shape)?;
        let mut infer_index: Option<usize> = None;
        let mut known_product: u64 = 1;
        let mut resolved = Vec::with_capacity(new_shape.len());

        for (index, &dim_value) in new_shape.iter().enumerate() {
            if dim_value < -1 {
                return Err(LoaderError::InvalidArgument(format!(
                    "invalid reshape dimension {dim_value} at axis {index}"
                )));
            }
            if dim_value == -1 {
                if infer_index.is_some() {
                    return Err(LoaderError::InvalidArgument(
                        "reshape allows at most one inferred (-1) dimension".into(),
                    ));
                }
                infer_index = Some(index);
                resolved.push(0);
            } else {
                let dim = usize::try_from(dim_value).map_err(|_| {
                    LoaderError::InvalidArgument("reshape dimension overflowed usize".into())
                })?;
                known_product = multiply_u64(known_product, dim as u64)?;
                resolved.push(dim);
            }
        }

        if let Some(index) = infer_index {
            if known_product == 0 {
                return Err(LoaderError::InvalidArgument(
                    "cannot infer -1 reshape dimension when another dimension is 0".into(),
                ));
            }
            if !total.is_multiple_of(known_product) {
                return Err(LoaderError::InvalidArgument(format!(
                    "cannot reshape tensor of {total} elements into shape {new_shape:?}"
                )));
            }
            resolved[index] = to_usize(total / known_product)?;
        } else if known_product != total {
            return Err(LoaderError::InvalidArgument(format!(
                "cannot reshape tensor of {total} elements into shape {new_shape:?}"
            )));
        }

        Ok(self.with_segments(Arc::clone(&self.segments), self.nbytes, resolved))
    }

    /// Zero-read narrow along `dim` (`[start .. start + length]`, supporting negative dims).
    pub fn narrow(&self, dim: isize, start: usize, length: usize) -> Result<Self> {
        let axis = normalize_dim(dim, self.shape.len())?;
        let dim_size = self.shape[axis];
        let end = start.checked_add(length).ok_or_else(|| {
            LoaderError::InvalidArgument("narrow start + length overflowed".into())
        })?;
        if end > dim_size {
            return Err(LoaderError::InvalidArgument(format!(
                "narrow(dim={dim}, start={start}, length={length}) out of bounds for dim {axis} size {dim_size}"
            )));
        }
        let mut new_shape = self.shape.clone();
        new_shape[axis] = length;
        if start == 0 && length == dim_size && self.nbytes > 0 {
            return Ok(self.clone());
        }

        let outer = compute_product_u64(&self.shape[..axis])?;
        let inner = compute_product_u64(&self.shape[axis + 1..])?;
        if outer == 0 || length == 0 || inner == 0 {
            let offset = match self.segments.as_ref() {
                [only] if outer > 0 => match only.layout {
                    SliceLayout::Contiguous { offset } => {
                        let element_bytes = self.dtype.element_bytes() as u64;
                        add_u64(
                            offset,
                            multiply_u64(multiply_u64(start as u64, inner)?, element_bytes)?,
                        )?
                    }
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(offset, new_shape);
        }
        if outer == 1 {
            self.slice_contiguous_elements(to_usize(multiply_u64(start as u64, inner)?)?, new_shape)
        } else {
            self.slice_strided_elements(
                to_usize(multiply_u64(start as u64, inner)?)?,
                to_usize(multiply_u64(length as u64, inner)?)?,
                to_usize(multiply_u64(dim_size as u64, inner)?)?,
                to_usize(outer)?,
                new_shape,
            )
        }
    }

    /// Split along `dim` into slices whose sizes sum to `shape[dim]`.
    pub fn split(&self, sizes: &[usize], dim: isize) -> Result<Vec<Self>> {
        let axis = normalize_dim(dim, self.shape.len())?;
        let dim_size = self.shape[axis];
        let sum: usize = sizes
            .iter()
            .try_fold(0usize, |accumulator, &size| accumulator.checked_add(size))
            .ok_or_else(|| LoaderError::InvalidArgument("split sizes overflowed".into()))?;
        if sum != dim_size {
            return Err(LoaderError::InvalidArgument(format!(
                "split sizes sum ({sum}) does not match dim {axis} size ({dim_size})"
            )));
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut cursor = 0usize;
        for &size in sizes {
            out.push(self.narrow(axis as isize, cursor, size)?);
            cursor += size;
        }
        Ok(out)
    }

    /// Slice a contiguous flattened C-order element span (`piper_kernels.weights.SlotSpan`).
    pub fn slice_contiguous_elements(
        &self,
        offset_elements: usize,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let total = compute_product_u64(&self.shape)?;
        let length_elements = compute_product_u64(&shape)?;
        let end_elements = add_u64(offset_elements as u64, length_elements)?;
        if end_elements > total {
            return Err(LoaderError::InvalidArgument(format!(
                "contiguous element span [{offset_elements}, {end_elements}) exceeds tensor numel {total}"
            )));
        }
        let first = self.first_segment()?;
        let element_bytes = self.dtype.element_bytes() as u64;
        let start_bytes = multiply_u64(offset_elements as u64, element_bytes)?;
        let size_bytes = multiply_u64(length_elements, element_bytes)?;
        if size_bytes == 0 {
            let offset = match self.segments.as_ref() {
                [only] => match only.layout {
                    SliceLayout::Contiguous { offset } => add_u64(offset, start_bytes)?,
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(offset, shape);
        }
        let raw = slice_segments_contiguous(&self.segments, start_bytes, size_bytes)?;
        let merged = coalesce_segments(raw, Arc::clone(&first.fingerprint), self.offset());
        Ok(self.with_segments(merged, size_bytes, shape))
    }

    /// Slice a regular 2-D strided flattened C-order element span (`StridedSlotSpan`).
    pub fn slice_strided_elements(
        &self,
        offset_elements: usize,
        chunk_elements: usize,
        stride_elements: usize,
        num_chunks: usize,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let total = compute_product_u64(&self.shape)?;
        let shape_elements = compute_product_u64(&shape)?;
        let span_elements = multiply_u64(chunk_elements as u64, num_chunks as u64)?;
        if shape_elements != span_elements {
            return Err(LoaderError::InvalidArgument(format!(
                "strided span elements ({span_elements}) do not match shape {shape:?} ({shape_elements})"
            )));
        }
        if num_chunks > 1 && chunk_elements > 0 && stride_elements < chunk_elements {
            return Err(LoaderError::InvalidArgument(format!(
                "strided slice stride ({stride_elements}) must be >= chunk ({chunk_elements})"
            )));
        }
        let offset_u64 = offset_elements as u64;
        if num_chunks > 0 && chunk_elements > 0 {
            let first_end = add_u64(offset_u64, chunk_elements as u64)?;
            let last_start = add_u64(
                offset_u64,
                multiply_u64((num_chunks - 1) as u64, stride_elements as u64)?,
            )?;
            let last_end = add_u64(last_start, chunk_elements as u64)?;
            if first_end > total || last_end > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "strided element span exceeds tensor numel {total}"
                )));
            }
        } else if offset_u64 > total {
            return Err(LoaderError::InvalidArgument(format!(
                "strided element offset {offset_elements} exceeds tensor numel {total}"
            )));
        }

        let first = self.first_segment()?;
        let element_bytes = self.dtype.element_bytes() as u64;
        let new_nbytes = multiply_u64(span_elements, element_bytes)?;
        let offset_bytes = multiply_u64(offset_u64, element_bytes)?;
        if new_nbytes == 0 {
            let offset = match self.segments.as_ref() {
                [only] if num_chunks > 0 => match only.layout {
                    SliceLayout::Contiguous { offset } => add_u64(offset, offset_bytes)?,
                    _ => self.offset(),
                },
                _ => self.offset(),
            };
            return self.with_empty(offset, shape);
        }

        let chunk_bytes_u64 = multiply_u64(chunk_elements as u64, element_bytes)?;
        let chunk_bytes = to_usize(chunk_bytes_u64)?;
        let stride_bytes = multiply_u64(stride_elements as u64, element_bytes)?;
        if let [only] = self.segments.as_ref() {
            let layout = match &only.layout {
                SliceLayout::Contiguous { offset } => SliceLayout::build_strided_2d(
                    add_u64(*offset, offset_bytes)?,
                    chunk_bytes,
                    stride_bytes,
                    num_chunks,
                ),
                SliceLayout::Strided2D {
                    offset: base_offset,
                    chunk_bytes: base_chunk,
                    stride_bytes: base_stride,
                    num_chunks: base_num,
                } if num_chunks == *base_num
                    && stride_bytes == *base_chunk as u64
                    && add_u64(offset_bytes, chunk_bytes_u64)? <= *base_chunk as u64 =>
                {
                    SliceLayout::build_strided_2d(
                        add_u64(*base_offset, offset_bytes)?,
                        chunk_bytes,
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
            let segment = FileSegment {
                fingerprint: Arc::clone(&only.fingerprint),
                layout,
                nbytes: new_nbytes,
            };
            return Ok(self.with_segments(Arc::from([segment]), new_nbytes, shape));
        }

        let total_bytes = multiply_u64(total, element_bytes)?;
        let aligned_segments = stride_bytes > 0
            && add_u64(offset_bytes, chunk_bytes_u64)? <= stride_bytes
            && multiply_u64(num_chunks as u64, stride_bytes)? == total_bytes
            && self.segments.iter().all(|segment| match &segment.layout {
                SliceLayout::Contiguous { .. } => segment.nbytes.is_multiple_of(stride_bytes),
                SliceLayout::Strided2D { chunk_bytes, .. } => *chunk_bytes as u64 == stride_bytes,
                SliceLayout::Gather { .. } => false,
            });
        let raw_segments = if aligned_segments {
            let mut out = Vec::with_capacity(self.segments.len());
            for segment in self.segments.iter() {
                let (layout, segment_chunks) = match &segment.layout {
                    SliceLayout::Contiguous { offset: base } => {
                        let count = to_usize(segment.nbytes / stride_bytes)?;
                        (
                            SliceLayout::build_strided_2d(
                                add_u64(*base, offset_bytes)?,
                                chunk_bytes,
                                stride_bytes,
                                count,
                            ),
                            count,
                        )
                    }
                    SliceLayout::Strided2D {
                        offset: base,
                        stride_bytes: base_stride,
                        num_chunks: count,
                        ..
                    } => (
                        SliceLayout::build_strided_2d(
                            add_u64(*base, offset_bytes)?,
                            chunk_bytes,
                            *base_stride,
                            *count,
                        ),
                        *count,
                    ),
                    SliceLayout::Gather { .. } => unreachable!(),
                };
                out.push(FileSegment {
                    fingerprint: Arc::clone(&segment.fingerprint),
                    layout,
                    nbytes: multiply_u64(segment_chunks as u64, chunk_bytes_u64)?,
                });
            }
            out
        } else {
            let mut out = Vec::new();
            for chunk_index in 0..num_chunks {
                let chunk_start = add_u64(
                    offset_bytes,
                    multiply_u64(chunk_index as u64, stride_bytes)?,
                )?;
                out.extend(slice_segments_contiguous(
                    &self.segments,
                    chunk_start,
                    chunk_bytes_u64,
                )?);
            }
            out
        };
        let merged = coalesce_segments(raw_segments, Arc::clone(&first.fingerprint), self.offset());
        Ok(self.with_segments(merged, new_nbytes, shape))
    }

    /// Slice variable-length flattened C-order element spans (`GatherSlotSpan`).
    pub fn slice_gather_elements(
        &self,
        offsets_elements: &[i64],
        lengths_elements: &[i64],
        shape: Vec<usize>,
    ) -> Result<Self> {
        if offsets_elements.len() != lengths_elements.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "gather offsets length ({}) != lengths length ({})",
                offsets_elements.len(),
                lengths_elements.len()
            )));
        }
        let total = compute_product_u64(&self.shape)?;
        let shape_elements = compute_product_u64(&shape)?;
        let element_bytes = self.dtype.element_bytes() as u64;

        let mut sum_elements = 0u64;
        let mut validated = Vec::with_capacity(offsets_elements.len());
        for (&offset, &length) in offsets_elements.iter().zip(lengths_elements) {
            if offset < 0 || length < 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span must have non-negative offset and length; got ({offset}, {length})"
                )));
            }
            let (offset_u64, length_u64) = (offset as u64, length as u64);
            if add_u64(offset_u64, length_u64)? > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span [{offset_u64}, {}) exceeds tensor numel {total}",
                    offset_u64 + length_u64
                )));
            }
            sum_elements = add_u64(sum_elements, length_u64)?;
            if length_u64 > 0 {
                validated.push((
                    multiply_u64(offset_u64, element_bytes)?,
                    multiply_u64(length_u64, element_bytes)?,
                ));
            }
        }
        if sum_elements != shape_elements {
            return Err(LoaderError::InvalidArgument(format!(
                "gather total elements ({sum_elements}) do not match shape {shape:?} ({shape_elements})"
            )));
        }
        let first = self.first_segment()?;
        let new_nbytes = multiply_u64(sum_elements, element_bytes)?;
        if new_nbytes == 0 {
            return self.with_empty(self.offset(), shape);
        }
        if let [only] = self.segments.as_ref() {
            let SliceLayout::Contiguous { offset } = only.layout else {
                return Err(LoaderError::InvalidArgument(
                    "slice_gather_elements requires a contiguous base slice".into(),
                ));
            };
            let mut raw_spans = Vec::with_capacity(validated.len());
            for (offset_bytes, size_bytes) in validated {
                raw_spans.push((add_u64(offset, offset_bytes)?, to_usize(size_bytes)?));
            }
            let segment = FileSegment {
                fingerprint: Arc::clone(&only.fingerprint),
                layout: SliceLayout::gather(offset, raw_spans),
                nbytes: new_nbytes,
            };
            return Ok(self.with_segments(Arc::from([segment]), new_nbytes, shape));
        }
        let mut raw = Vec::new();
        for (offset_bytes, size_bytes) in validated {
            raw.extend(slice_segments_contiguous(
                &self.segments,
                offset_bytes,
                size_bytes,
            )?);
        }
        let merged = coalesce_segments(raw, Arc::clone(&first.fingerprint), self.offset());
        Ok(self.with_segments(merged, new_nbytes, shape))
    }
}
