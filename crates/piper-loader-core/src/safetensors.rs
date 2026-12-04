use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use serde::Deserialize;

use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};

/// Maximum permitted `.safetensors` JSON header size (100 MiB).
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Maximum permitted JSON nesting depth before delegating to `serde_json`.
pub const MAX_JSON_DEPTH: usize = 32;

/// Tensor element data types supported by `.safetensors`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F8E4M3,
    F8E5M2,
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    /// Parse a `.safetensors` dtype string (e.g. `"BF16"`, `"F8_E4M3"`).
    pub fn parse_safetensors(s: &str) -> Result<Self> {
        match s {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            other => Err(LoaderError::Checkpoint(format!(
                "unsupported safetensors dtype: {other:?}"
            ))),
        }
    }

    /// Size of one element in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Canonical PyTorch dtype attribute name (e.g. `"bfloat16"`, `"float8_e4m3fn"`).
    #[must_use]
    pub const fn torch_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "uint8",
            Self::I8 => "int8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::U32 => "uint32",
            Self::I32 => "int32",
            Self::U64 => "uint64",
            Self::I64 => "int64",
            Self::F8E4M3 => "float8_e4m3fn",
            Self::F8E5M2 => "float8_e5m2",
            Self::F16 => "float16",
            Self::BF16 => "bfloat16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

/// Immutable OS file fingerprint used to detect checkpoint replacement or truncation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub len: u64,
    pub modified_ns: i128,
    pub identity_hi: u64,
    pub identity_lo: u64,
}

impl FileFingerprint {
    /// Capture file metadata and OS identity for `path`.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        Self::from_open_file(path_ref.to_path_buf(), &file)
    }

    /// Capture file metadata and OS identity from an already-open file handle.
    pub fn from_open_file(path: PathBuf, file: &File) -> Result<Self> {
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(LoaderError::Checkpoint(format!(
                "checkpoint path is not a regular file: {}",
                path.display()
            )));
        }
        let modified_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos() as i128)
            .unwrap_or(0);
        let (identity_hi, identity_lo) = os_file_identity(file, &meta)?;
        Ok(Self {
            path,
            len: meta.len(),
            modified_ns,
            identity_hi,
            identity_lo,
        })
    }

    /// Verify that an open file still matches this fingerprint.
    pub fn verify_open_file(&self, file: &File) -> Result<()> {
        let current = Self::from_open_file(self.path.clone(), file)?;
        if current.len != self.len
            || current.modified_ns != self.modified_ns
            || current.identity_hi != self.identity_hi
            || current.identity_lo != self.identity_lo
        {
            return Err(LoaderError::Checkpoint(format!(
                "checkpoint file changed on disk: {}",
                self.path.display()
            )));
        }
        Ok(())
    }
}

#[cfg(unix)]
fn os_file_identity(_file: &File, meta: &std::fs::Metadata) -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Ok((meta.dev(), meta.ino()))
}

#[cfg(windows)]
fn os_file_identity(file: &File, _meta: &std::fs::Metadata) -> Result<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle() as _, &mut info) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let idx = ((info.nFileIndexHigh as u64) << 32) | (info.nFileIndexLow as u64);
    Ok((info.dwVolumeSerialNumber as u64, idx))
}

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
    /// adjacent contiguous spans, collapsing uniform-stride sequences to `Strided2D`,
    /// and collapsing 0- or 1-span results to `Contiguous`.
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

    /// Slice a logical contiguous byte range `[start_byte, start_byte + len_bytes)`
    /// out of this layout. Caller guarantees `start_byte + len_bytes <= nbytes`.
    fn slice_byte_range(&self, start_byte: u64, len_bytes: u64) -> Result<Self> {
        match self {
            Self::Contiguous { offset } => {
                let new_off = offset.checked_add(start_byte).ok_or_else(|| {
                    LoaderError::InvalidArgument("slice offset overflowed".into())
                })?;
                Ok(Self::Contiguous { offset: new_off })
            }
            Self::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
                ..
            } => {
                if len_bytes == 0 {
                    return Ok(Self::Contiguous { offset: *offset });
                }
                let cb_u64 = *chunk_bytes as u64;
                if start_byte.is_multiple_of(cb_u64) && len_bytes.is_multiple_of(cb_u64) {
                    let first_chunk = start_byte / cb_u64;
                    let count = usize::try_from(len_bytes / cb_u64).map_err(|_| {
                        LoaderError::InvalidArgument("slice chunk count overflowed".into())
                    })?;
                    let delta = first_chunk.checked_mul(*stride_bytes).ok_or_else(|| {
                        LoaderError::InvalidArgument("strided offset overflowed".into())
                    })?;
                    let new_off = offset.checked_add(delta).ok_or_else(|| {
                        LoaderError::InvalidArgument("strided offset overflowed".into())
                    })?;
                    return Ok(Self::strided_2d(
                        new_off,
                        *chunk_bytes,
                        *stride_bytes,
                        count,
                    ));
                }
                let proj = LayoutProjector::new(self)?;
                let mut out = Vec::new();
                proj.project(start_byte, len_bytes, &mut out)?;
                Ok(Self::gather(*offset, out))
            }
            Self::Gather { .. } => {
                if len_bytes == 0 {
                    return Ok(Self::Contiguous {
                        offset: self.first_offset(),
                    });
                }
                let proj = LayoutProjector::new(self)?;
                let mut out = Vec::new();
                proj.project(start_byte, len_bytes, &mut out)?;
                Ok(Self::gather(self.first_offset(), out))
            }
        }
    }
}

/// Helper for projecting logical byte ranges through any existing `SliceLayout`
/// in O(1) for `Contiguous`/`Strided2D` and O(log N) per range for `Gather`.
enum LayoutProjector<'a> {
    Contiguous {
        offset: u64,
    },
    Strided2D {
        offset: u64,
        chunk_bytes: u64,
        stride_bytes: u64,
    },
    Gather {
        spans: &'a [(u64, usize)],
        prefix: Vec<u64>,
    },
}

impl<'a> LayoutProjector<'a> {
    fn new(layout: &'a SliceLayout) -> Result<Self> {
        match layout {
            SliceLayout::Contiguous { offset } => Ok(Self::Contiguous { offset: *offset }),
            SliceLayout::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
                ..
            } => {
                if *chunk_bytes == 0 {
                    return Err(LoaderError::InvalidArgument(
                        "invalid Strided2D layout with chunk_bytes == 0".into(),
                    ));
                }
                Ok(Self::Strided2D {
                    offset: *offset,
                    chunk_bytes: *chunk_bytes as u64,
                    stride_bytes: *stride_bytes,
                })
            }
            SliceLayout::Gather { spans } => {
                let mut prefix = Vec::with_capacity(spans.len() + 1);
                let mut acc = 0u64;
                prefix.push(0);
                for &(_, len) in spans.iter() {
                    acc = acc.checked_add(len as u64).ok_or_else(|| {
                        LoaderError::InvalidArgument("gather span total overflowed".into())
                    })?;
                    prefix.push(acc);
                }
                Ok(Self::Gather { spans, prefix })
            }
        }
    }

    fn project(&self, start_byte: u64, len_bytes: u64, out: &mut Vec<(u64, usize)>) -> Result<()> {
        if len_bytes == 0 {
            return Ok(());
        }
        match self {
            Self::Contiguous { offset } => {
                let file_off = offset.checked_add(start_byte).ok_or_else(|| {
                    LoaderError::InvalidArgument("projected offset overflowed".into())
                })?;
                let len = usize::try_from(len_bytes).map_err(|_| {
                    LoaderError::InvalidArgument("projected span length overflowed".into())
                })?;
                out.push((file_off, len));
            }
            Self::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
            } => {
                let mut cur = start_byte;
                let end = start_byte.checked_add(len_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("projected byte range overflowed".into())
                })?;
                while cur < end {
                    let chunk_idx = cur / *chunk_bytes;
                    let in_chunk = cur % *chunk_bytes;
                    let avail = *chunk_bytes - in_chunk;
                    let take = avail.min(end - cur);
                    let file_off = offset
                        .checked_add(chunk_idx.checked_mul(*stride_bytes).ok_or_else(|| {
                            LoaderError::InvalidArgument("strided chunk offset overflowed".into())
                        })?)
                        .and_then(|o| o.checked_add(in_chunk))
                        .ok_or_else(|| {
                            LoaderError::InvalidArgument("strided file offset overflowed".into())
                        })?;
                    let take_usize = usize::try_from(take).map_err(|_| {
                        LoaderError::InvalidArgument("strided span length overflowed".into())
                    })?;
                    out.push((file_off, take_usize));
                    cur += take;
                }
            }
            Self::Gather { spans, prefix } => {
                let end = start_byte.checked_add(len_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("projected gather range overflowed".into())
                })?;
                let mut idx = prefix
                    .partition_point(|&p| p <= start_byte)
                    .saturating_sub(1);
                let mut cur = start_byte;
                while cur < end {
                    let &(span_off, span_len) = spans.get(idx).ok_or_else(|| {
                        LoaderError::InvalidArgument("projected range exceeds gather spans".into())
                    })?;
                    let in_span = cur - prefix[idx];
                    let avail = (span_len as u64).saturating_sub(in_span);
                    let take = avail.min(end - cur);
                    if take > 0 {
                        let file_off = span_off.checked_add(in_span).ok_or_else(|| {
                            LoaderError::InvalidArgument("gather file offset overflowed".into())
                        })?;
                        let take_usize = usize::try_from(take).map_err(|_| {
                            LoaderError::InvalidArgument("gather span length overflowed".into())
                        })?;
                        out.push((file_off, take_usize));
                        cur += take;
                    }
                    idx += 1;
                }
            }
        }
        Ok(())
    }
}

fn checked_prod_u64(dims: &[usize]) -> Result<u64> {
    dims.iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
        .ok_or_else(|| LoaderError::InvalidArgument("shape element count overflowed".into()))
}

fn normalize_dim(dim: isize, ndim: usize) -> Result<usize> {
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

/// Handle-free byte-layout descriptor pointing into an indexed checkpoint file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSlice {
    pub file_id: u32,
    pub layout: SliceLayout,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSlice {
    /// Starting byte offset of this slice's first span.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.layout.first_offset()
    }

    /// Whether this slice maps to a single contiguous byte range on disk.
    #[must_use]
    pub const fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Logical element count across all dimensions.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    fn numel_u64(&self) -> Result<u64> {
        checked_prod_u64(&self.shape)
    }

    /// Metadata-only reshape preserving the exact physical byte layout (zero disk I/O).
    ///
    /// Supports at most one `-1` inferred dimension, matching PyTorch `Tensor.reshape`.
    pub fn reshape(&self, new_shape: &[isize]) -> Result<Self> {
        let total = self.numel_u64()?;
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
                known_prod = known_prod.checked_mul(dim as u64).ok_or_else(|| {
                    LoaderError::InvalidArgument("reshape element count overflowed".into())
                })?;
                resolved.push(dim);
            }
        }

        if let Some(idx) = infer_idx {
            if known_prod == 0 {
                return Err(LoaderError::InvalidArgument(
                    "cannot infer -1 reshape dimension when another dimension is 0".into(),
                ));
            }
            if total % known_prod != 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "cannot reshape tensor of {total} elements into shape {new_shape:?}"
                )));
            }
            resolved[idx] = usize::try_from(total / known_prod).map_err(|_| {
                LoaderError::InvalidArgument("inferred reshape dimension overflowed usize".into())
            })?;
        } else if known_prod != total {
            return Err(LoaderError::InvalidArgument(format!(
                "cannot reshape tensor of {total} elements into shape {new_shape:?}"
            )));
        }

        Ok(Self {
            file_id: self.file_id,
            layout: self.layout.clone(),
            nbytes: self.nbytes,
            dtype: self.dtype,
            shape: resolved,
        })
    }

    /// Narrow along `dim` (`[start .. start + len]`, supporting negative dims)
    /// without reading file payload bytes.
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

        let outer_elems = checked_prod_u64(&self.shape[..d])?;
        let inner_elems = checked_prod_u64(&self.shape[d + 1..])?;
        let eb = self.dtype.elem_bytes() as u64;
        let inner_bytes = inner_elems
            .checked_mul(eb)
            .ok_or_else(|| LoaderError::InvalidArgument("inner byte stride overflowed".into()))?;
        let new_nbytes = outer_elems
            .checked_mul(len as u64)
            .and_then(|v| v.checked_mul(inner_bytes))
            .ok_or_else(|| LoaderError::InvalidArgument("slice nbytes overflowed".into()))?;
        let mut new_shape = self.shape.clone();
        new_shape[d] = len;

        let new_layout = if start == 0 && len == dim_size && new_nbytes > 0 {
            self.layout.clone()
        } else if outer_elems == 1 {
            let start_byte = (start as u64)
                .checked_mul(inner_bytes)
                .ok_or_else(|| LoaderError::InvalidArgument("byte offset overflowed".into()))?;
            self.layout.slice_byte_range(start_byte, new_nbytes)?
        } else if new_nbytes == 0 {
            match &self.layout {
                SliceLayout::Contiguous { offset } if outer_elems > 0 => {
                    let delta = (start as u64).checked_mul(inner_bytes).ok_or_else(|| {
                        LoaderError::InvalidArgument("byte offset overflowed".into())
                    })?;
                    SliceLayout::Contiguous {
                        offset: offset.checked_add(delta).ok_or_else(|| {
                            LoaderError::InvalidArgument("slice offset overflowed".into())
                        })?,
                    }
                }
                _ => SliceLayout::Contiguous {
                    offset: self.layout.first_offset(),
                },
            }
        } else {
            match &self.layout {
                SliceLayout::Contiguous { offset } => {
                    let stride_bytes =
                        (dim_size as u64).checked_mul(inner_bytes).ok_or_else(|| {
                            LoaderError::InvalidArgument("strided byte stride overflowed".into())
                        })?;
                    let chunk_bytes_u64 =
                        (len as u64).checked_mul(inner_bytes).ok_or_else(|| {
                            LoaderError::InvalidArgument("strided chunk size overflowed".into())
                        })?;
                    let chunk_bytes = usize::try_from(chunk_bytes_u64).map_err(|_| {
                        LoaderError::InvalidArgument("strided chunk size exceeds usize".into())
                    })?;
                    let num_chunks = usize::try_from(outer_elems).map_err(|_| {
                        LoaderError::InvalidArgument("strided chunk count exceeds usize".into())
                    })?;
                    let delta = (start as u64).checked_mul(inner_bytes).ok_or_else(|| {
                        LoaderError::InvalidArgument("byte offset overflowed".into())
                    })?;
                    let new_offset = offset.checked_add(delta).ok_or_else(|| {
                        LoaderError::InvalidArgument("slice offset overflowed".into())
                    })?;
                    SliceLayout::strided_2d(new_offset, chunk_bytes, stride_bytes, num_chunks)
                }
                SliceLayout::Strided2D {
                    offset,
                    chunk_bytes,
                    stride_bytes,
                    num_chunks,
                } => {
                    let expected_chunk = (dim_size as u64).checked_mul(inner_bytes);
                    if outer_elems != *num_chunks as u64
                        || expected_chunk != Some(*chunk_bytes as u64)
                    {
                        return Err(LoaderError::InvalidArgument(format!(
                            "cannot narrow dim {d} on non-contiguous strided slice whose shape {:?} does not align with its {num_chunks} x {chunk_bytes}B chunks",
                            self.shape
                        )));
                    }
                    let new_chunk_u64 = (len as u64).checked_mul(inner_bytes).ok_or_else(|| {
                        LoaderError::InvalidArgument("strided chunk size overflowed".into())
                    })?;
                    let new_chunk = usize::try_from(new_chunk_u64).map_err(|_| {
                        LoaderError::InvalidArgument("strided chunk size exceeds usize".into())
                    })?;
                    let delta = (start as u64).checked_mul(inner_bytes).ok_or_else(|| {
                        LoaderError::InvalidArgument("byte offset overflowed".into())
                    })?;
                    let new_offset = offset.checked_add(delta).ok_or_else(|| {
                        LoaderError::InvalidArgument("slice offset overflowed".into())
                    })?;
                    SliceLayout::strided_2d(new_offset, new_chunk, *stride_bytes, *num_chunks)
                }
                SliceLayout::Gather { .. } => {
                    return Err(LoaderError::InvalidArgument(format!(
                        "cannot narrow dim {d} on a gathered non-contiguous slice"
                    )));
                }
            }
        };

        Ok(Self {
            file_id: self.file_id,
            layout: new_layout,
            nbytes: new_nbytes,
            dtype: self.dtype,
            shape: new_shape,
        })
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

    /// Slice a contiguous element span `[offset_elems, offset_elems + prod(shape))`
    /// in flattened C-order (matches `piper_kernels.weights.SlotSpan`).
    pub fn slice_contiguous_elems(&self, offset_elems: usize, shape: Vec<usize>) -> Result<Self> {
        let total = self.numel_u64()?;
        let len_elems = checked_prod_u64(&shape)?;
        let off_u64 = offset_elems as u64;
        let end_elems = off_u64
            .checked_add(len_elems)
            .ok_or_else(|| LoaderError::InvalidArgument("element span overflowed".into()))?;
        if end_elems > total {
            return Err(LoaderError::InvalidArgument(format!(
                "contiguous element span [{offset_elems}, {end_elems}) exceeds tensor numel {total}"
            )));
        }
        let eb = self.dtype.elem_bytes() as u64;
        let start_byte = off_u64.checked_mul(eb).ok_or_else(|| {
            LoaderError::InvalidArgument("element offset bytes overflowed".into())
        })?;
        let new_nbytes = len_elems.checked_mul(eb).ok_or_else(|| {
            LoaderError::InvalidArgument("element length bytes overflowed".into())
        })?;
        let new_layout = self.layout.slice_byte_range(start_byte, new_nbytes)?;
        Ok(Self {
            file_id: self.file_id,
            layout: new_layout,
            nbytes: new_nbytes,
            dtype: self.dtype,
            shape,
        })
    }

    /// Slice a regular 2-D strided element span in flattened C-order
    /// (matches `piper_kernels.weights.StridedSlotSpan`).
    pub fn slice_strided_elems(
        &self,
        offset_elems: usize,
        chunk_elems: usize,
        stride_elems: usize,
        num_chunks: usize,
        shape: Vec<usize>,
    ) -> Result<Self> {
        let total = self.numel_u64()?;
        let shape_elems = checked_prod_u64(&shape)?;
        let span_elems = (chunk_elems as u64)
            .checked_mul(num_chunks as u64)
            .ok_or_else(|| {
                LoaderError::InvalidArgument("strided element count overflowed".into())
            })?;
        if shape_elems != span_elems {
            return Err(LoaderError::InvalidArgument(format!(
                "strided span elements ({span_elems}) do not match shape {shape:?} ({shape_elems})"
            )));
        }
        let off_u64 = offset_elems as u64;
        if num_chunks > 0 && chunk_elems > 0 {
            let last_end = off_u64
                .checked_add(
                    ((num_chunks - 1) as u64)
                        .checked_mul(stride_elems as u64)
                        .ok_or_else(|| {
                            LoaderError::InvalidArgument("strided element stride overflowed".into())
                        })?,
                )
                .and_then(|v| v.checked_add(chunk_elems as u64))
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("strided element end overflowed".into())
                })?;
            let first_end = off_u64.checked_add(chunk_elems as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("strided element end overflowed".into())
            })?;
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

        let eb = self.dtype.elem_bytes() as u64;
        let new_nbytes = span_elems
            .checked_mul(eb)
            .ok_or_else(|| LoaderError::InvalidArgument("strided byte size overflowed".into()))?;
        if new_nbytes == 0 {
            let off_byte = off_u64.checked_mul(eb).ok_or_else(|| {
                LoaderError::InvalidArgument("strided offset bytes overflowed".into())
            })?;
            let new_layout = self.layout.slice_byte_range(off_byte, 0)?;
            return Ok(Self {
                file_id: self.file_id,
                layout: new_layout,
                nbytes: 0,
                dtype: self.dtype,
                shape,
            });
        }

        let off_bytes = off_u64.checked_mul(eb).ok_or_else(|| {
            LoaderError::InvalidArgument("strided offset bytes overflowed".into())
        })?;
        let chunk_bytes_u64 = (chunk_elems as u64)
            .checked_mul(eb)
            .ok_or_else(|| LoaderError::InvalidArgument("strided chunk bytes overflowed".into()))?;
        let chunk_bytes = usize::try_from(chunk_bytes_u64)
            .map_err(|_| LoaderError::InvalidArgument("strided chunk bytes exceed usize".into()))?;
        let stride_bytes = (stride_elems as u64).checked_mul(eb).ok_or_else(|| {
            LoaderError::InvalidArgument("strided stride bytes overflowed".into())
        })?;

        let new_layout = match &self.layout {
            SliceLayout::Contiguous { offset } => {
                let new_off = offset.checked_add(off_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("strided file offset overflowed".into())
                })?;
                SliceLayout::strided_2d(new_off, chunk_bytes, stride_bytes, num_chunks)
            }
            SliceLayout::Strided2D {
                offset: base_off,
                chunk_bytes: base_chunk,
                stride_bytes: base_stride,
                num_chunks: base_num,
            } if num_chunks == *base_num
                && stride_bytes == *base_chunk as u64
                && off_bytes
                    .checked_add(chunk_bytes_u64)
                    .is_some_and(|end| end <= *base_chunk as u64) =>
            {
                let new_off = base_off.checked_add(off_bytes).ok_or_else(|| {
                    LoaderError::InvalidArgument("nested strided file offset overflowed".into())
                })?;
                SliceLayout::strided_2d(new_off, chunk_bytes, *base_stride, num_chunks)
            }
            _ => {
                let proj = LayoutProjector::new(&self.layout)?;
                let mut spans = Vec::with_capacity(num_chunks);
                for i in 0..num_chunks {
                    let s = off_bytes
                        .checked_add((i as u64).checked_mul(stride_bytes).ok_or_else(|| {
                            LoaderError::InvalidArgument("strided chunk start overflowed".into())
                        })?)
                        .ok_or_else(|| {
                            LoaderError::InvalidArgument("strided chunk start overflowed".into())
                        })?;
                    proj.project(s, chunk_bytes_u64, &mut spans)?;
                }
                SliceLayout::gather(self.layout.first_offset(), spans)
            }
        };

        Ok(Self {
            file_id: self.file_id,
            layout: new_layout,
            nbytes: new_nbytes,
            dtype: self.dtype,
            shape,
        })
    }

    /// Slice variable-length element spans in flattened C-order
    /// (matches `piper_kernels.weights.GatherSlotSpan`).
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
        let total = self.numel_u64()?;
        let shape_elems = checked_prod_u64(&shape)?;
        let eb = self.dtype.elem_bytes() as u64;

        let mut sum_elems = 0u64;
        for (&off, &len) in offsets_elems.iter().zip(lengths_elems) {
            if off < 0 || len < 0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span must have non-negative offset and length; got ({off}, {len})"
                )));
            }
            let off_u = off as u64;
            let len_u = len as u64;
            let end_u = off_u
                .checked_add(len_u)
                .ok_or_else(|| LoaderError::InvalidArgument("gather span end overflowed".into()))?;
            if end_u > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather span [{off_u}, {end_u}) exceeds tensor numel {total}"
                )));
            }
            sum_elems = sum_elems.checked_add(len_u).ok_or_else(|| {
                LoaderError::InvalidArgument("gather total elements overflowed".into())
            })?;
        }
        if sum_elems != shape_elems {
            return Err(LoaderError::InvalidArgument(format!(
                "gather total elements ({sum_elems}) do not match shape {shape:?} ({shape_elems})"
            )));
        }

        let new_nbytes = sum_elems
            .checked_mul(eb)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        let proj = LayoutProjector::new(&self.layout)?;
        let mut raw_spans = Vec::with_capacity(offsets_elems.len());
        for (&off, &len) in offsets_elems.iter().zip(lengths_elems) {
            if len == 0 {
                continue;
            }
            let start_b = (off as u64).checked_mul(eb).ok_or_else(|| {
                LoaderError::InvalidArgument("gather offset bytes overflowed".into())
            })?;
            let len_b = (len as u64).checked_mul(eb).ok_or_else(|| {
                LoaderError::InvalidArgument("gather length bytes overflowed".into())
            })?;
            proj.project(start_b, len_b, &mut raw_spans)?;
        }
        let new_layout = SliceLayout::gather(self.layout.first_offset(), raw_spans);

        Ok(Self {
            file_id: self.file_id,
            layout: new_layout,
            nbytes: new_nbytes,
            dtype: self.dtype,
            shape,
        })
    }
}

/// Handle-free index over one `.safetensors` file or a sharded `*.safetensors.index.json`.
#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    files: Vec<FileFingerprint>,
    tensors: BTreeMap<String, TensorSlice>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsIndex {
    /// Open and parse a `.safetensors` file or `*.safetensors.index.json`.
    ///
    /// Closes all OS file descriptors before returning. When
    /// `allow_external_symlinks` is `false`, rejects symlinks resolving outside
    /// the checkpoint's parent directory.
    pub fn open(path: impl AsRef<Path>, allow_external_symlinks: bool) -> Result<Self> {
        let path = path.as_ref();
        let parent_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let canonical_parent = if !allow_external_symlinks {
            Some(parent_dir.canonicalize()?)
        } else {
            None
        };

        let name_str = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name_str.ends_with(".index.json") {
            Self::open_sharded(path, parent_dir, canonical_parent.as_deref())
        } else {
            if let Some(root) = canonical_parent.as_deref() {
                check_within_dir(path, root)?;
            }
            let mut files = Vec::with_capacity(1);
            let mut tensors = BTreeMap::new();
            let mut metadata = BTreeMap::new();
            parse_single_safetensors(path, 0, &mut files, &mut tensors, Some(&mut metadata))?;
            Ok(Self {
                files,
                tensors,
                metadata,
            })
        }
    }

    fn open_sharded(
        index_path: &Path,
        parent_dir: &Path,
        canonical_root: Option<&Path>,
    ) -> Result<Self> {
        if let Some(root) = canonical_root {
            check_within_dir(index_path, root)?;
        }
        let raw = std::fs::read(index_path)?;
        if raw.len() as u64 > MAX_HEADER_BYTES {
            return Err(LoaderError::Checkpoint(
                "sharded index JSON exceeds maximum permitted header size".into(),
            ));
        }
        check_json_depth(&raw, MAX_JSON_DEPTH)?;
        let parsed: ShardedIndexJson = serde_json::from_slice(&raw)
            .map_err(|e| LoaderError::Checkpoint(format!("invalid sharded index JSON: {e}")))?;
        if parsed.weight_map.is_empty() {
            return Err(LoaderError::Checkpoint(
                "sharded index weight_map is empty".into(),
            ));
        }

        // Collect unique validated shard filenames in deterministic order.
        let mut shard_names: Vec<String> = Vec::new();
        let mut seen_shards: BTreeMap<String, usize> = BTreeMap::new();
        for shard in parsed.weight_map.values() {
            validate_relative_shard_path(shard)?;
            if !seen_shards.contains_key(shard) {
                let id = shard_names.len();
                seen_shards.insert(shard.clone(), id);
                shard_names.push(shard.clone());
            }
        }

        let mut files = Vec::with_capacity(shard_names.len());
        let mut all_shard_tensors: Vec<BTreeMap<String, TensorSlice>> =
            Vec::with_capacity(shard_names.len());
        for (idx, shard_rel) in shard_names.iter().enumerate() {
            let shard_path = parent_dir.join(shard_rel);
            if let Some(root) = canonical_root {
                check_within_dir(&shard_path, root)?;
            }
            let mut shard_map = BTreeMap::new();
            parse_single_safetensors(&shard_path, idx as u32, &mut files, &mut shard_map, None)?;
            all_shard_tensors.push(shard_map);
        }

        let mut tensors = BTreeMap::new();
        for (key, shard_rel) in &parsed.weight_map {
            let shard_idx = seen_shards[shard_rel];
            let slice = all_shard_tensors[shard_idx].get(key).ok_or_else(|| {
                LoaderError::Checkpoint(format!(
                    "tensor {key:?} listed in index weight_map is missing from shard {shard_rel:?}"
                ))
            })?;
            tensors.insert(key.clone(), slice.clone());
        }

        Ok(Self {
            files,
            tensors,
            metadata: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorSlice> {
        self.tensors.get(name)
    }

    #[must_use]
    pub fn files(&self) -> &[FileFingerprint] {
        &self.files
    }

    #[must_use]
    pub fn file(&self, file_id: u32) -> Option<&FileFingerprint> {
        self.files.get(file_id as usize)
    }

    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Read a tensor slice's exact bytes into a new CPU buffer after verifying
    /// file identity.
    pub fn read_slice_bytes(&self, slice: &TensorSlice) -> Result<Vec<u8>> {
        let fp = self.file(slice.file_id).ok_or_else(|| {
            LoaderError::InvalidArgument(format!("unknown file_id {}", slice.file_id))
        })?;
        let nbytes = usize::try_from(slice.nbytes).map_err(|_| {
            LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
        })?;
        let mut buf = vec![0u8; nbytes];
        DirectFileReader::new(false).read_layout(fp, &slice.layout, &mut buf)?;
        Ok(buf)
    }
}

#[derive(Deserialize)]
struct ShardedIndexJson {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn check_within_dir(path: &Path, canonical_root: &Path) -> Result<()> {
    let resolved = path.canonicalize()?;
    if !resolved.starts_with(canonical_root) {
        return Err(LoaderError::Checkpoint(format!(
            "path {} resolves outside checkpoint directory {}",
            path.display(),
            canonical_root.display()
        )));
    }
    Ok(())
}

fn validate_relative_shard_path(rel: &str) -> Result<()> {
    let p = Path::new(rel);
    if p.is_absolute() || !rel.ends_with(".safetensors") {
        return Err(LoaderError::Checkpoint(format!(
            "shard entry must be a relative .safetensors path: {rel:?}"
        )));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(LoaderError::Checkpoint(format!(
                    "shard entry contains disallowed path component: {rel:?}"
                )));
            }
        }
    }
    Ok(())
}

fn check_json_depth(bytes: &[u8], max_depth: usize) -> Result<()> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return Err(LoaderError::Checkpoint(format!(
                        "JSON header nesting depth exceeds limit ({max_depth})"
                    )));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_single_safetensors(
    path: &Path,
    file_id: u32,
    files: &mut Vec<FileFingerprint>,
    out_tensors: &mut BTreeMap<String, TensorSlice>,
    mut out_metadata: Option<&mut BTreeMap<String, String>>,
) -> Result<()> {
    let mut file = File::open(path)?;
    let fp = FileFingerprint::from_open_file(path.to_path_buf(), &file)?;
    if fp.len < 8 {
        return Err(LoaderError::Checkpoint(format!(
            "safetensors file too small (< 8 bytes): {}",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| LoaderError::Checkpoint("safetensors header length overflowed".into()))?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES || data_base > fp.len {
        return Err(LoaderError::Checkpoint(format!(
            "invalid safetensors header length in {}",
            path.display()
        )));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    check_json_depth(&header_bytes, MAX_JSON_DEPTH)?;

    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| LoaderError::Checkpoint(format!("invalid safetensors header JSON: {e}")))?;

    let payload_len = fp.len - data_base;
    for (name, val) in raw_map {
        if name == "__metadata__" {
            if let Some(meta_out) = out_metadata.as_deref_mut()
                && let Some(obj) = val.as_object()
            {
                for (mk, mv) in obj {
                    if let Some(s) = mv.as_str() {
                        meta_out.insert(mk.clone(), s.to_owned());
                    }
                }
            }
            continue;
        }
        let raw: RawTensorHeader = serde_json::from_value(val)
            .map_err(|e| LoaderError::Checkpoint(format!("invalid tensor entry {name:?}: {e}")))?;
        let dtype = DType::parse_safetensors(&raw.dtype)?;
        let [rel_start, rel_end] = raw.data_offsets;
        if rel_start > rel_end || rel_end > payload_len {
            return Err(LoaderError::Checkpoint(format!(
                "tensor {name:?} data_offsets [{rel_start}, {rel_end}] out of payload bounds ({payload_len})"
            )));
        }
        let expected_elems: u64 = raw
            .shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| {
                LoaderError::Checkpoint(format!("tensor {name:?} shape product overflowed"))
            })?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.elem_bytes() as u64)
            .ok_or_else(|| {
                LoaderError::Checkpoint(format!("tensor {name:?} byte size overflowed"))
            })?;
        let actual_bytes = rel_end - rel_start;
        if actual_bytes != expected_bytes {
            return Err(LoaderError::Checkpoint(format!(
                "tensor {name:?} byte span {actual_bytes} != expected {expected_bytes}"
            )));
        }
        out_tensors.insert(
            name,
            TensorSlice {
                file_id,
                layout: SliceLayout::Contiguous {
                    offset: data_base + rel_start,
                },
                nbytes: actual_bytes,
                dtype,
                shape: raw.shape,
            },
        );
    }

    files.push(fp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0u64;
        for &(name, dtype, shape, data) in tensors {
            let end = offset + data.len() as u64;
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&header_bytes).unwrap();
        for &(_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn single_file_and_dim0_narrow_split() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("model.safetensors");
        let payload: Vec<u8> = (0u8..48).collect();
        write_test_safetensors(&p, &[("w", "F32", &[4, 3], &payload)]);

        let idx = SafetensorsIndex::open(&p, false).unwrap();
        assert_eq!(idx.len(), 1);
        let w = idx.get("w").unwrap();
        assert_eq!(w.shape, vec![4, 3]);
        assert_eq!(w.nbytes, 48);
        assert_eq!(idx.read_slice_bytes(w).unwrap(), payload);

        let parts = w.split(&[1, 3], 0).unwrap();
        assert_eq!(parts[0].shape, vec![1, 3]);
        assert_eq!(parts[1].shape, vec![3, 3]);
        assert!(parts[0].is_contiguous());
        assert!(parts[1].is_contiguous());
        assert_eq!(idx.read_slice_bytes(&parts[0]).unwrap(), payload[..12]);
        assert_eq!(idx.read_slice_bytes(&parts[1]).unwrap(), payload[12..]);
    }

    #[test]
    fn reshape_and_dim1_slicing_and_chaining() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("model.safetensors");
        // [4, 6] of U16 (48 bytes total, element value = r * 10 + c)
        let mut payload = Vec::with_capacity(48);
        for r in 0u16..4 {
            for c in 0u16..6 {
                payload.extend_from_slice(&(r * 10 + c).to_le_bytes());
            }
        }
        write_test_safetensors(&p, &[("w", "U16", &[4, 6], &payload)]);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let w = idx.get("w").unwrap();

        // Metadata-only reshape (including -1 inference and error checks).
        let r3d = w.reshape(&[2, -1, 3]).unwrap();
        assert_eq!(r3d.shape, vec![2, 4, 3]);
        assert_eq!(r3d.layout, w.layout);
        assert_eq!(idx.read_slice_bytes(&r3d).unwrap(), payload);
        assert!(w.reshape(&[5, 5]).is_err());
        assert!(w.reshape(&[-1, -1]).is_err());
        assert!(w.reshape(&[-2, 12]).is_err());
        assert!(w.narrow(0, 0, 0).unwrap().reshape(&[-1, 0]).is_err());

        // dim=1 split and narrow (including negative dim=-1).
        let cols = w.split(&[2, 4], 1).unwrap();
        assert_eq!(cols[0].shape, vec![4, 2]);
        assert_eq!(cols[1].shape, vec![4, 4]);
        assert!(!cols[0].is_contiguous());
        assert!(!cols[1].is_contiguous());
        // Full-width dim=1 narrow collapses back to Contiguous!
        assert!(w.narrow(1, 0, 6).unwrap().is_contiguous());
        // Layout for dim=0 [2, 6] and dim=1 [4, 3] share start offset & nbytes (24B)
        // but MUST have distinct layouts!
        let d0_half = w.narrow(0, 0, 2).unwrap();
        let d1_half = w.narrow(-1, 0, 3).unwrap();
        assert_eq!(d0_half.offset(), d1_half.offset());
        assert_eq!(d0_half.nbytes, d1_half.nbytes);
        assert_ne!(d0_half.layout, d1_half.layout);

        let read_u16s = |sl: &TensorSlice| -> Vec<u16> {
            idx.read_slice_bytes(sl)
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect()
        };
        assert_eq!(read_u16s(&cols[0]), vec![0, 1, 10, 11, 20, 21, 30, 31]);
        assert_eq!(
            read_u16s(&cols[1]),
            vec![2, 3, 4, 5, 12, 13, 14, 15, 22, 23, 24, 25, 32, 33, 34, 35]
        );

        // Chaining dim=1 -> dim=0, dim=0 -> dim=1, and dim=1 -> dim=1!
        let c_then_r = cols[1].narrow(0, 1, 2).unwrap();
        let r_then_c = w.narrow(0, 1, 2).unwrap().narrow(1, 2, 4).unwrap();
        assert_eq!(read_u16s(&c_then_r), vec![12, 13, 14, 15, 22, 23, 24, 25]);
        assert_eq!(read_u16s(&c_then_r), read_u16s(&r_then_c));
        assert_eq!(c_then_r.layout, r_then_c.layout);

        let sub_col = cols[1].narrow(1, 1, 2).unwrap();
        assert_eq!(read_u16s(&sub_col), vec![3, 4, 13, 14, 23, 24, 33, 34]);

        // Narrowing dim=1 on a reshaped non-contiguous slice whose shape breaks chunk alignment
        // must fail loudly instead of computing wrong offsets.
        let reshaped_strided = cols[1].reshape(&[2, 8]).unwrap();
        assert!(reshaped_strided.narrow(1, 1, 2).is_err());
        // Narrowing dim=0 on reshaped non-contiguous slice (even cutting mid-chunk!) stays exact.
        let reshaped_cut = cols[1].reshape(&[8, 2]).unwrap();
        let mid_cut = reshaped_cut.narrow(0, 1, 2).unwrap();
        assert_eq!(read_u16s(&mid_cut), vec![4, 5, 12, 13]);

        // 3-D dim=1 and dim=2 slicing.
        let d3_1 = r3d.narrow(1, 1, 2).unwrap();
        assert_eq!(d3_1.shape, vec![2, 2, 3]);
        assert_eq!(
            read_u16s(&d3_1),
            vec![3, 4, 5, 10, 11, 12, 23, 24, 25, 30, 31, 32]
        );

        // Element-span helpers (SlotSpan, StridedSlotSpan, GatherSlotSpan).
        let sp_contig = w.slice_contiguous_elems(6, vec![2, 6]).unwrap();
        assert_eq!(
            read_u16s(&sp_contig),
            read_u16s(&w.narrow(0, 1, 2).unwrap())
        );

        let sp_strided = w.slice_strided_elems(2, 3, 6, 4, vec![4, 3]).unwrap();
        assert_eq!(
            read_u16s(&sp_strided),
            read_u16s(&w.narrow(1, 2, 3).unwrap())
        );

        let sp_gather = w
            .slice_gather_elems(&[1, 8, 19], &[2, 3, 2], vec![7])
            .unwrap();
        assert_eq!(read_u16s(&sp_gather), vec![1, 2, 12, 13, 14, 31, 32]);

        // Adjacent gather spans collapse automatically into Contiguous.
        let sp_adj = w.slice_gather_elems(&[2, 5], &[3, 4], vec![7]).unwrap();
        assert!(sp_adj.is_contiguous());
        assert_eq!(read_u16s(&sp_adj), vec![2, 3, 4, 5, 10, 11, 12]);

        // Uniform-stride gather collapses canonically into Strided2D!
        let sp_unif_gather = w
            .slice_gather_elems(&[2, 8, 14, 20], &[3, 3, 3, 3], vec![4, 3])
            .unwrap();
        assert_eq!(sp_unif_gather.layout, sp_strided.layout);

        // outer_elems == 1 narrow on reshaped Strided2D and full-axis no-op on Gather.
        let lead1 = cols[1]
            .reshape(&[1, 4, 4])
            .unwrap()
            .narrow(1, 1, 2)
            .unwrap();
        assert_eq!(read_u16s(&lead1), read_u16s(&c_then_r));
        let g_noop = sp_gather.narrow(0, 0, 7).unwrap();
        assert_eq!(g_noop.layout, sp_gather.layout);
    }

    #[test]
    fn sharded_index_and_path_traversal_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let s0 = dir.path().join("shard-0.safetensors");
        let s1 = dir.path().join("shard-1.safetensors");
        write_test_safetensors(&s0, &[("a", "U8", &[4], &[1, 2, 3, 4])]);
        write_test_safetensors(&s1, &[("b", "U8", &[4], &[5, 6, 7, 8])]);

        let idx_path = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &idx_path,
            serde_json::json!({
                "weight_map": {
                    "a": "shard-0.safetensors",
                    "b": "shard-1.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let idx = SafetensorsIndex::open(&idx_path, false).unwrap();
        assert_eq!(idx.len(), 2);
        assert_eq!(
            idx.read_slice_bytes(idx.get("a").unwrap()).unwrap(),
            &[1, 2, 3, 4]
        );
        assert_eq!(
            idx.read_slice_bytes(idx.get("b").unwrap()).unwrap(),
            &[5, 6, 7, 8]
        );

        // Reject traversal path in weight_map.
        let bad = dir.path().join("bad.safetensors.index.json");
        std::fs::write(&bad, r#"{"weight_map": {"a": "../escape.safetensors"}}"#).unwrap();
        assert!(SafetensorsIndex::open(&bad, false).is_err());
    }

    #[test]
    fn rejects_deep_json_and_detects_file_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let deep = format!("{}{}", "[".repeat(64), "]".repeat(64));
        assert!(check_json_depth(deep.as_bytes(), MAX_JSON_DEPTH).is_err());

        let p = dir.path().join("mut.safetensors");
        write_test_safetensors(&p, &[("w", "U8", &[4], &[9, 8, 7, 6])]);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let slice = idx.get("w").unwrap().clone();
        // Truncate/mutate the file on disk -> read_slice_bytes must fail.
        std::fs::write(&p, b"short").unwrap();
        assert!(idx.read_slice_bytes(&slice).is_err());
    }
}
