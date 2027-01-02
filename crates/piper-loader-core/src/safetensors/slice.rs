use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;

use super::DType;
use super::layout::{
    FileSegment, SliceLayout, add_u64, coalesce_segments, compute_product_u64, multiply_u64,
    normalize_dim, slice_segments_contiguous, slice_single_layout_contiguous,
    slice_single_layout_strided, to_usize,
};
use crate::error::{LoaderError, Result};

/// Zero-copy OS-identity key for [`FileTensor`] deduplication and tied-weight equivalence.
///
/// Compares OS file identity `(identity_high, identity_low, size_bytes, modified_nanoseconds)`
/// plus `(layout, nbytes)` per segment while ignoring filesystem path spellings/symlinks.
#[derive(Debug, Clone)]
pub struct FileTensorIdentity(Arc<[FileSegment]>);

impl PartialEq for FileTensorIdentity {
    fn eq(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.0, &other.0) {
            return true;
        }
        self.0.len() == other.0.len()
            && self.0.iter().zip(other.0.iter()).all(|(lhs, rhs)| {
                lhs.fingerprint.identity_high == rhs.fingerprint.identity_high
                    && lhs.fingerprint.identity_low == rhs.fingerprint.identity_low
                    && lhs.fingerprint.size_bytes == rhs.fingerprint.size_bytes
                    && lhs.fingerprint.modified_nanoseconds == rhs.fingerprint.modified_nanoseconds
                    && lhs.nbytes == rhs.nbytes
                    && lhs.layout == rhs.layout
            })
    }
}

impl Eq for FileTensorIdentity {}

impl Hash for FileTensorIdentity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for segment in self.0.iter() {
            segment.fingerprint.identity_high.hash(state);
            segment.fingerprint.identity_low.hash(state);
            segment.fingerprint.size_bytes.hash(state);
            segment.fingerprint.modified_nanoseconds.hash(state);
            segment.layout.hash(state);
            segment.nbytes.hash(state);
        }
    }
}

/// Handle-free byte-layout descriptor pointing into one or more indexed checkpoint files.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileTensor {
    pub segments: Arc<[FileSegment]>,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl FileTensor {
    /// Return a zero-copy OS-identity key over this tensor's segments.
    #[must_use]
    pub fn identity(&self) -> FileTensorIdentity {
        FileTensorIdentity(Arc::clone(&self.segments))
    }

    /// Validate segment invariants (`<= isize::MAX`, non-empty segments, exact byte sum) and
    /// invoke `on_segment(byte_offset, segment_bytes, segment)` for every non-empty segment.
    pub fn validate_segments<'a>(
        &'a self,
        mut on_segment: impl FnMut(usize, usize, &'a FileSegment),
    ) -> Result<usize> {
        let total_bytes = usize::try_from(self.nbytes)
            .ok()
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("slice nbytes exceeds isize::MAX".into())
            })?;
        if self.segments.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "empty FileTensor segments".into(),
            ));
        }
        let mut cursor = 0usize;
        for segment in self.segments.as_ref() {
            let segment_bytes = usize::try_from(segment.nbytes).map_err(|_| {
                LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
            })?;
            let next = cursor.checked_add(segment_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("concatenated slice offset overflowed".into())
            })?;
            if next > total_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "segment byte sum ({next}) exceeds slice nbytes ({total_bytes})"
                )));
            }
            if segment_bytes > 0 {
                on_segment(cursor, segment_bytes, segment);
            }
            cursor = next;
        }
        if cursor != total_bytes {
            return Err(LoaderError::InvalidArgument(format!(
                "segment byte sum ({cursor}) != slice nbytes ({total_bytes})"
            )));
        }
        Ok(total_bytes)
    }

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
        if self.shape.contains(&0) {
            return 0;
        }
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

    fn with_empty(&self, shape: Vec<usize>) -> Result<Self> {
        let first = self.first_segment()?;
        Ok(self.with_segments(
            Arc::from([FileSegment {
                fingerprint: Arc::clone(&first.fingerprint),
                layout: SliceLayout::Contiguous { offset: 0 },
                nbytes: 0,
            }]),
            0,
            shape,
        ))
    }

    fn cat_parts(parts: &[&FileTensor], dim: isize, stack: bool) -> Result<Self> {
        let op = if stack {
            "FileTensor::stack"
        } else {
            "FileTensor::cat"
        };
        let Some(&first) = parts.first() else {
            return Err(LoaderError::InvalidArgument(format!(
                "{op} requires a non-empty sequence of tensors"
            )));
        };
        let axis = normalize_dim(dim, first.shape.len() + usize::from(stack))?;
        if axis != 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "{op} only supports dim=0; got dim={dim}"
            )));
        }
        let first_segment = first.first_segment()?;
        let mut total_dim0 = if stack { parts.len() } else { 0 };
        if stack && total_dim0 as u64 > i64::MAX as u64 {
            return Err(LoaderError::InvalidArgument(
                "stacked dim0 size exceeds i64::MAX".into(),
            ));
        }
        let mut total_nbytes = 0u64;
        let mut raw_segments: Vec<FileSegment> = Vec::with_capacity(parts.len());
        for (index, &part) in parts.iter().enumerate() {
            if part.dtype != first.dtype {
                return Err(LoaderError::InvalidArgument(format!(
                    "{op} entry {index} dtype {:?} != entry 0 dtype {:?}",
                    part.dtype, first.dtype
                )));
            }
            let shape_ok = if stack {
                part.shape == first.shape
            } else {
                part.shape.len() == first.shape.len() && part.shape[1..] == first.shape[1..]
            };
            if !shape_ok {
                let verb = if stack { "!=" } else { "incompatible with" };
                return Err(LoaderError::InvalidArgument(format!(
                    "{op} entry {index} shape {:?} {verb} entry 0 shape {:?}",
                    part.shape, first.shape
                )));
            }
            if part.segments.is_empty() {
                return Err(LoaderError::InvalidArgument(
                    "empty FileTensor segments".into(),
                ));
            }
            if !stack {
                total_dim0 = total_dim0.checked_add(part.shape[0]).ok_or_else(|| {
                    LoaderError::InvalidArgument("concatenated dim0 size overflowed".into())
                })?;
                if total_dim0 as u64 > i64::MAX as u64 {
                    return Err(LoaderError::InvalidArgument(
                        "concatenated dim0 size exceeds i64::MAX".into(),
                    ));
                }
            }
            total_nbytes = add_u64(total_nbytes, part.nbytes)?;
            raw_segments.extend(part.segments.iter().cloned());
        }
        let tail = if stack {
            &first.shape[..]
        } else {
            &first.shape[1..]
        };
        let mut out_shape = Vec::with_capacity(1 + tail.len());
        out_shape.push(total_dim0);
        out_shape.extend_from_slice(tail);
        let segments = coalesce_segments(raw_segments, Arc::clone(&first_segment.fingerprint));
        Ok(Self {
            segments,
            nbytes: total_nbytes,
            dtype: first.dtype,
            shape: out_shape,
        })
    }

    /// Zero-read concatenation of tensors along `dim=0` across one or more checkpoint files.
    pub fn cat(parts: &[&FileTensor], dim: isize) -> Result<Self> {
        Self::cat_parts(parts, dim, false)
    }

    /// Zero-read stacking of matching tensors along a new leading `dim=0`.
    pub fn stack(parts: &[&FileTensor], dim: isize) -> Result<Self> {
        Self::cat_parts(parts, dim, true)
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
            return self.with_empty(new_shape);
        }
        self.slice_strided_elements(
            to_usize(multiply_u64(start as u64, inner)?)?,
            to_usize(multiply_u64(length as u64, inner)?)?,
            to_usize(multiply_u64(dim_size as u64, inner)?)?,
            to_usize(outer)?,
            new_shape,
        )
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

    /// Zero-read unbind along `dim` (removes `dim`, matching `torch.Tensor.unbind`).
    pub fn unbind(&self, dim: isize) -> Result<Vec<Self>> {
        let axis = normalize_dim(dim, self.shape.len())?;
        let dim_size = self.shape[axis];
        let mut output_shape = Vec::with_capacity(self.shape.len() - 1);
        output_shape.extend_from_slice(&self.shape[..axis]);
        output_shape.extend_from_slice(&self.shape[axis + 1..]);
        let mut out = Vec::with_capacity(dim_size);
        for index in 0..dim_size {
            let mut part = self.narrow(axis as isize, index, 1)?;
            part.shape = output_shape.clone();
            out.push(part);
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
            return self.with_empty(shape);
        }
        let raw = slice_segments_contiguous(&self.segments, start_bytes, size_bytes)?;
        let merged = coalesce_segments(raw, Arc::clone(&first.fingerprint));
        Ok(self.with_segments(merged, size_bytes, shape))
    }

    /// Slice a regular 2-D strided flattened C-order element span (`StridedSlotSpan`).
    pub fn slice_strided_elements(
        &self,
        offset_elements: usize,
        run_elements: usize,
        stride_elements: usize,
        num_runs: usize,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let total = compute_product_u64(&self.shape)?;
        let shape_elements = compute_product_u64(&shape)?;
        let span_elements = multiply_u64(run_elements as u64, num_runs as u64)?;
        if shape_elements != span_elements {
            return Err(LoaderError::InvalidArgument(format!(
                "strided span elements ({span_elements}) do not match shape {shape:?} ({shape_elements})"
            )));
        }
        if num_runs > 1 && run_elements > 0 && stride_elements < run_elements {
            return Err(LoaderError::InvalidArgument(format!(
                "strided slice stride ({stride_elements}) must be >= run ({run_elements})"
            )));
        }
        let offset_u64 = offset_elements as u64;
        if num_runs > 0 && run_elements > 0 {
            let first_end = add_u64(offset_u64, run_elements as u64)?;
            let last_start = add_u64(
                offset_u64,
                multiply_u64((num_runs - 1) as u64, stride_elements as u64)?,
            )?;
            let last_end = add_u64(last_start, run_elements as u64)?;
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

        if span_elements == 0 {
            return self.with_empty(shape);
        }
        if num_runs == 1 || stride_elements == run_elements {
            return self.slice_contiguous_elements(offset_elements, shape);
        }

        let first = self.first_segment()?;
        let element_bytes = self.dtype.element_bytes() as u64;
        let new_nbytes = multiply_u64(span_elements, element_bytes)?;
        let offset_bytes = multiply_u64(offset_u64, element_bytes)?;
        let run_bytes_u64 = multiply_u64(run_elements as u64, element_bytes)?;
        let run_bytes = to_usize(run_bytes_u64)?;
        let stride_bytes = multiply_u64(stride_elements as u64, element_bytes)?;
        let first_run_end = add_u64(offset_bytes, run_bytes_u64)?;
        // Verify byte offsets up to the final run fit in u64 before partitioning.
        let _ = add_u64(
            add_u64(
                offset_bytes,
                multiply_u64((num_runs - 1) as u64, stride_bytes)?,
            )?,
            run_bytes_u64,
        )?;

        // Partition overlapping runs per physical segment so every segment emits at most
        // 3 output segments (leading clipped run, interior Strided2D run, trailing clipped
        // run), keeping output strictly O(segments) instead of O(num_runs).
        let push_contiguous =
            |out: &mut Vec<FileSegment>, segment: &FileSegment, start: u64, take_bytes: u64| {
                out.push(FileSegment {
                    fingerprint: Arc::clone(&segment.fingerprint),
                    layout: slice_single_layout_contiguous(&segment.layout, start, take_bytes)?,
                    nbytes: take_bytes,
                });
                Ok::<(), LoaderError>(())
            };

        let mut raw_segments = Vec::with_capacity(self.segments.len());
        let mut segment_start = 0u64;
        for segment in self.segments.iter() {
            let segment_end = add_u64(segment_start, segment.nbytes)?;
            if segment.nbytes == 0 || segment_end <= offset_bytes {
                segment_start = segment_end;
                continue;
            }
            let first_index_u64 = if segment_start < first_run_end {
                0
            } else {
                (segment_start - first_run_end) / stride_bytes + 1
            };
            if first_index_u64 >= num_runs as u64 {
                break;
            }
            let first_index = first_index_u64 as usize;
            let end_index = (((segment_end - 1 - offset_bytes) / stride_bytes) + 1)
                .min(num_runs as u64) as usize;
            if first_index >= end_index {
                segment_start = segment_end;
                continue;
            }

            let first_start = offset_bytes + (first_index as u64) * stride_bytes;
            let first_end = first_start + run_bytes_u64;
            let full_start = if first_start < segment_start || first_end > segment_end {
                let overlap_start = first_start.max(segment_start);
                let overlap_end = first_end.min(segment_end);
                push_contiguous(
                    &mut raw_segments,
                    segment,
                    overlap_start - segment_start,
                    overlap_end - overlap_start,
                )?;
                first_index + 1
            } else {
                first_index
            };

            let mut trailing_partial: Option<(u64, u64)> = None;
            let full_end = if end_index > full_start {
                let last_start = offset_bytes + ((end_index - 1) as u64) * stride_bytes;
                let last_end = last_start + run_bytes_u64;
                if last_end > segment_end {
                    trailing_partial = Some((last_start - segment_start, segment_end - last_start));
                    end_index - 1
                } else {
                    end_index
                }
            } else {
                full_start
            };

            let full_count = full_end - full_start;
            if full_count > 0 {
                let segment_offset =
                    offset_bytes + (full_start as u64) * stride_bytes - segment_start;
                if full_count == 1 {
                    push_contiguous(&mut raw_segments, segment, segment_offset, run_bytes_u64)?;
                } else {
                    raw_segments.push(FileSegment {
                        fingerprint: Arc::clone(&segment.fingerprint),
                        layout: slice_single_layout_strided(
                            &segment.layout,
                            segment_offset,
                            run_bytes,
                            stride_bytes,
                            full_count,
                            &self.shape,
                        )?,
                        nbytes: multiply_u64(full_count as u64, run_bytes_u64)?,
                    });
                }
            }

            if let Some((relative_start, take_bytes)) = trailing_partial {
                push_contiguous(&mut raw_segments, segment, relative_start, take_bytes)?;
            }

            segment_start = segment_end;
        }

        let merged = coalesce_segments(raw_segments, Arc::clone(&first.fingerprint));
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
            return self.with_empty(shape);
        }
        if let [only] = self.segments.as_ref()
            && let SliceLayout::Contiguous { offset } = only.layout
        {
            let mut raw_spans = Vec::with_capacity(validated.len());
            for (offset_bytes, size_bytes) in validated {
                raw_spans.push((add_u64(offset, offset_bytes)?, to_usize(size_bytes)?));
            }
            let segment = FileSegment {
                fingerprint: Arc::clone(&only.fingerprint),
                layout: SliceLayout::gather(raw_spans),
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
        let merged = coalesce_segments(raw, Arc::clone(&first.fingerprint));
        Ok(self.with_segments(merged, new_nbytes, shape))
    }
}
