use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};

use crate::direct_io::DirectFileReader;
use crate::error::{LoaderError, Result};

/// Maximum permitted `.safetensors` JSON header size (100 MiB).
pub const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Maximum permitted JSON nesting depth before delegating to `serde_json`.
pub const MAX_JSON_DEPTH: usize = 32;

/// Maximum permitted tensor rank (matches PyTorch ATen `MAX_DIMS`).
pub const MAX_TENSOR_NDIM: usize = 64;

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

/// Open `path` read-only without blocking on Unix FIFOs and verify via `fstat`
/// that it refers to a regular file.
pub(crate) fn open_regular_file(path: &Path) -> Result<File> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = File::open(path)?;

    if !file.metadata()?.is_file() {
        return Err(LoaderError::Checkpoint(format!(
            "checkpoint path is not a regular file: {}",
            path.display()
        )));
    }
    Ok(file)
}

impl FileFingerprint {
    /// Capture file metadata and OS identity for `path`.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = open_regular_file(path_ref)?;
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

    // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain Win32 POD struct initialized by the OS call.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `file` is a valid open Windows file handle and `&mut info` is valid writable storage.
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

fn add_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| LoaderError::InvalidArgument("slice arithmetic overflowed".into()))
}

fn mul_u64(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| LoaderError::InvalidArgument("slice arithmetic overflowed".into()))
}

fn to_usize(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| LoaderError::InvalidArgument("slice size exceeds usize".into()))
}

fn checked_prod_u64(dims: &[usize]) -> Result<u64> {
    dims.iter().try_fold(1u64, |acc, &d| mul_u64(acc, d as u64))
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

/// One physical file segment inside a concatenated [`TensorSlice`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileSegment {
    pub fp: Arc<FileFingerprint>,
    pub layout: SliceLayout,
    pub nbytes: u64,
}

fn coalesce_segments(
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

fn slice_segments_contiguous(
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

/// Handle-free byte-layout descriptor pointing into one or more indexed checkpoint files.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSlice {
    pub file_id: u32,
    pub layout: SliceLayout,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Populated for concatenated (`cat`) slices; `None` for single-index single-file slices.
    pub segments: Option<Arc<[FileSegment]>>,
}

impl TensorSlice {
    /// Starting byte offset of this slice's first span.
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.segments
            .as_deref()
            .and_then(|s| s.first())
            .map_or_else(
                || self.layout.first_offset(),
                |seg| seg.layout.first_offset(),
            )
    }

    /// Whether this slice maps to a single contiguous byte range in one file.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        match &self.segments {
            None => self.layout.is_contiguous(),
            Some(segs) => segs.len() == 1 && segs[0].layout.is_contiguous(),
        }
    }

    /// Logical element count across all dimensions.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    fn with_layout(&self, layout: SliceLayout, nbytes: u64, shape: Vec<usize>) -> Self {
        Self {
            file_id: self.file_id,
            layout,
            nbytes,
            dtype: self.dtype,
            shape,
            segments: None,
        }
    }

    fn with_segments(&self, segs: Arc<[FileSegment]>, nbytes: u64, shape: Vec<usize>) -> Self {
        let first_layout = segs
            .first()
            .map_or_else(|| self.layout.clone(), |s| s.layout.clone());
        Self {
            file_id: self.file_id,
            layout: first_layout,
            nbytes,
            dtype: self.dtype,
            shape,
            segments: Some(segs),
        }
    }

    fn with_empty(&self, fallback_offset: u64, shape: Vec<usize>) -> Self {
        match &self.segments {
            Some(segs) if !segs.is_empty() => self.with_segments(
                Arc::from([FileSegment {
                    fp: Arc::clone(&segs[0].fp),
                    layout: SliceLayout::Contiguous {
                        offset: segs[0].layout.first_offset(),
                    },
                    nbytes: 0,
                }]),
                0,
                shape,
            ),
            _ => self.with_layout(
                SliceLayout::Contiguous {
                    offset: fallback_offset,
                },
                0,
                shape,
            ),
        }
    }

    /// Zero-read concatenation of slices along `dim=0` across one or more checkpoint indices.
    pub fn cat(parts: &[(&SafetensorsIndex, &TensorSlice)], dim: isize) -> Result<Self> {
        if parts.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "TensorSlice::cat requires a non-empty sequence of slices".into(),
            ));
        }
        let mut resolved = Vec::with_capacity(parts.len());
        for &(idx, sl) in parts {
            let fp = if let Some(segs) = &sl.segments {
                Arc::clone(
                    &segs
                        .first()
                        .ok_or_else(|| {
                            LoaderError::InvalidArgument("empty multi-segment TensorSlice".into())
                        })?
                        .fp,
                )
            } else {
                let f = idx.file(sl.file_id).ok_or_else(|| {
                    LoaderError::InvalidArgument(format!("unknown file_id {}", sl.file_id))
                })?;
                Arc::new(f.clone())
            };
            resolved.push((fp, sl));
        }
        Self::cat_with_fps(&resolved, dim)
    }

    /// Zero-read concatenation of slices along `dim=0` with explicit file fingerprints.
    pub fn cat_with_fps(
        parts: &[(Arc<FileFingerprint>, &TensorSlice)],
        dim: isize,
    ) -> Result<Self> {
        if parts.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "TensorSlice::cat requires a non-empty sequence of slices".into(),
            ));
        }
        let (first_fp, first) = &parts[0];
        let d = normalize_dim(dim, first.shape.len())?;
        if d != 0 {
            return Err(LoaderError::InvalidArgument(format!(
                "TensorSlice::cat only supports dim=0; got dim={dim}"
            )));
        }
        let tail = &first.shape[1..];
        let mut total_dim0 = 0usize;
        let mut total_nbytes = 0u64;
        let mut raw_segs: Vec<FileSegment> = Vec::with_capacity(parts.len());
        for (idx, (fp, sl)) in parts.iter().enumerate() {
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
            total_dim0 = total_dim0.checked_add(sl.shape[0]).ok_or_else(|| {
                LoaderError::InvalidArgument("concatenated dim0 size overflowed".into())
            })?;
            if total_dim0 as u64 > i64::MAX as u64 {
                return Err(LoaderError::InvalidArgument(
                    "concatenated dim0 size exceeds i64::MAX".into(),
                ));
            }
            total_nbytes = add_u64(total_nbytes, sl.nbytes)?;
            if let Some(segs) = &sl.segments {
                raw_segs.extend(segs.iter().cloned());
            } else {
                raw_segs.push(FileSegment {
                    fp: Arc::clone(fp),
                    layout: sl.layout.clone(),
                    nbytes: sl.nbytes,
                });
            }
        }
        let mut out_shape = Vec::with_capacity(first.shape.len());
        out_shape.push(total_dim0);
        out_shape.extend_from_slice(tail);
        let segs = coalesce_segments(raw_segs, Arc::clone(first_fp), first.offset());
        Ok(Self {
            file_id: first.file_id,
            layout: segs[0].layout.clone(),
            nbytes: total_nbytes,
            dtype: first.dtype,
            shape: out_shape,
            segments: Some(segs),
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

        Ok(match &self.segments {
            None => self.with_layout(self.layout.clone(), self.nbytes, resolved),
            Some(segs) => self.with_segments(Arc::clone(segs), self.nbytes, resolved),
        })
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
            let off = match &self.layout {
                SliceLayout::Contiguous { offset } if self.segments.is_none() && outer > 0 => {
                    let eb = self.dtype.elem_bytes() as u64;
                    add_u64(*offset, mul_u64(mul_u64(start as u64, inner)?, eb)?)?
                }
                _ => self.offset(),
            };
            return Ok(self.with_empty(off, new_shape));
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
        let eb = self.dtype.elem_bytes() as u64;
        let start_b = mul_u64(offset_elems as u64, eb)?;
        let len_b = mul_u64(len_elems, eb)?;
        if let Some(segs) = &self.segments {
            let first_fp = Arc::clone(
                &segs
                    .first()
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("empty multi-segment TensorSlice".into())
                    })?
                    .fp,
            );
            if len_b == 0 {
                return Ok(self.with_empty(self.offset(), shape));
            }
            let raw = slice_segments_contiguous(segs, start_b, len_b)?;
            let merged = coalesce_segments(raw, first_fp, self.offset());
            return Ok(self.with_segments(merged, len_b, shape));
        }
        let layout = slice_single_layout_contiguous(&self.layout, start_b, len_b)?;
        Ok(self.with_layout(layout, len_b, shape))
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

        let eb = self.dtype.elem_bytes() as u64;
        let new_nbytes = mul_u64(span_elems, eb)?;
        let off_b = mul_u64(off_u64, eb)?;
        if new_nbytes == 0 {
            let off = match &self.layout {
                SliceLayout::Contiguous { offset } if self.segments.is_none() && num_chunks > 0 => {
                    add_u64(*offset, off_b)?
                }
                _ => self.offset(),
            };
            return Ok(self.with_empty(off, shape));
        }

        let chunk_b_u64 = mul_u64(chunk_elems as u64, eb)?;
        let chunk_b = to_usize(chunk_b_u64)?;
        let stride_b = mul_u64(stride_elems as u64, eb)?;
        if let Some(segs) = &self.segments {
            let first_fp = Arc::clone(
                &segs
                    .first()
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("empty multi-segment TensorSlice".into())
                    })?
                    .fp,
            );
            let total_b = mul_u64(total, eb)?;
            let aligned_segments = stride_b > 0
                && add_u64(off_b, chunk_b_u64)? <= stride_b
                && mul_u64(num_chunks as u64, stride_b)? == total_b
                && segs.iter().all(|s| match &s.layout {
                    SliceLayout::Contiguous { .. } => s.nbytes.is_multiple_of(stride_b),
                    SliceLayout::Strided2D { chunk_bytes, .. } => *chunk_bytes as u64 == stride_b,
                    SliceLayout::Gather { .. } => false,
                });
            let raw_segs = if aligned_segments {
                let mut out = Vec::with_capacity(segs.len());
                for seg in segs.iter() {
                    let (layout, seg_chunks) = match &seg.layout {
                        SliceLayout::Contiguous { offset: base } => {
                            let c = to_usize(seg.nbytes / stride_b)?;
                            (
                                SliceLayout::strided_2d(
                                    add_u64(*base, off_b)?,
                                    chunk_b,
                                    stride_b,
                                    c,
                                ),
                                c,
                            )
                        }
                        SliceLayout::Strided2D {
                            offset: base,
                            stride_bytes: base_stride,
                            num_chunks: c,
                            ..
                        } => (
                            SliceLayout::strided_2d(
                                add_u64(*base, off_b)?,
                                chunk_b,
                                *base_stride,
                                *c,
                            ),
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
                    out.extend(slice_segments_contiguous(segs, c_start, chunk_b_u64)?);
                }
                out
            };
            let merged = coalesce_segments(raw_segs, first_fp, self.offset());
            return Ok(self.with_segments(merged, new_nbytes, shape));
        }
        let layout = match &self.layout {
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
                && off_b
                    .checked_add(chunk_b_u64)
                    .is_some_and(|end| end <= *base_chunk as u64) =>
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
        Ok(self.with_layout(layout, new_nbytes, shape))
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
        let new_nbytes = mul_u64(sum_elems, eb)?;
        if let Some(segs) = &self.segments {
            let first = segs.first().ok_or_else(|| {
                LoaderError::InvalidArgument("empty multi-segment TensorSlice".into())
            })?;
            if new_nbytes == 0 {
                return Ok(self.with_empty(self.offset(), shape));
            }
            if segs.len() == 1
                && let SliceLayout::Contiguous { offset } = first.layout
            {
                let mut raw_spans = Vec::with_capacity(validated.len());
                for (off_b, len_b) in validated {
                    raw_spans.push((add_u64(offset, off_b)?, to_usize(len_b)?));
                }
                let seg = FileSegment {
                    fp: Arc::clone(&first.fp),
                    layout: SliceLayout::gather(offset, raw_spans),
                    nbytes: new_nbytes,
                };
                return Ok(self.with_segments(Arc::from([seg]), new_nbytes, shape));
            }
            let mut raw = Vec::new();
            for (off_b, len_b) in validated {
                raw.extend(slice_segments_contiguous(segs, off_b, len_b)?);
            }
            let merged = coalesce_segments(raw, Arc::clone(&first.fp), self.offset());
            return Ok(self.with_segments(merged, new_nbytes, shape));
        }
        let SliceLayout::Contiguous { offset } = self.layout else {
            return Err(LoaderError::InvalidArgument(
                "slice_gather_elems requires a contiguous base slice".into(),
            ));
        };
        let mut raw_spans = Vec::with_capacity(validated.len());
        for (off_b, len_b) in validated {
            raw_spans.push((add_u64(offset, off_b)?, to_usize(len_b)?));
        }
        Ok(self.with_layout(SliceLayout::gather(offset, raw_spans), new_nbytes, shape))
    }
}

/// Handle-free index over one `.safetensors` file or a sharded `*.safetensors.index.json`.
#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    files: Vec<FileFingerprint>,
    tensors: BTreeMap<String, TensorSlice>,
    shard_metadata: Vec<BTreeMap<String, String>>,
    /// Merged `__metadata__` across shards (populated only when `shard_metadata.len() > 1`).
    merged_metadata: Option<BTreeMap<String, String>>,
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
        if name_str.to_ascii_lowercase().ends_with(".index.json") {
            Self::open_sharded(path, parent_dir, canonical_parent.as_deref())
        } else {
            if let Some(root) = canonical_parent.as_deref() {
                check_within_dir(path, root)?;
            }
            let mut files = Vec::with_capacity(1);
            let mut tensors = BTreeMap::new();
            let mut metadata = BTreeMap::new();
            parse_single_safetensors(path, 0, &mut files, &mut tensors, &mut metadata)?;
            Ok(Self {
                files,
                tensors,
                shard_metadata: vec![metadata],
                merged_metadata: None,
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
        let file = open_regular_file(index_path)?;
        let meta = file.metadata()?;
        if meta.len() > MAX_HEADER_BYTES {
            return Err(LoaderError::Checkpoint(
                "sharded index JSON exceeds maximum permitted header size".into(),
            ));
        }
        let mut raw = Vec::new();
        file.take(MAX_HEADER_BYTES + 1).read_to_end(&mut raw)?;
        if raw.len() as u64 > MAX_HEADER_BYTES {
            return Err(LoaderError::Checkpoint(
                "sharded index JSON exceeds maximum permitted header size".into(),
            ));
        }
        check_json_depth(&raw, MAX_JSON_DEPTH)?;
        let parsed: ShardedIndexJson = serde_json::from_slice(&raw)
            .map_err(|e| LoaderError::Checkpoint(format!("invalid sharded index JSON: {e}")))?;
        let weight_map = parsed.weight_map.0;
        if weight_map.is_empty() {
            return Err(LoaderError::Checkpoint(
                "sharded index weight_map is empty".into(),
            ));
        }

        // Collect unique normalized shard paths sorted deterministically by shard path.
        let mut normalized_shards: BTreeSet<PathBuf> = BTreeSet::new();
        let mut key_to_shard: Vec<(String, PathBuf)> = Vec::with_capacity(weight_map.len());
        for (key, shard) in weight_map {
            let norm = validate_relative_shard_path(&shard)?;
            normalized_shards.insert(norm.clone());
            key_to_shard.push((key, norm));
        }

        let shard_paths: Vec<PathBuf> = normalized_shards.into_iter().collect();
        let shard_to_idx: BTreeMap<PathBuf, usize> = shard_paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();

        let mut files = Vec::with_capacity(shard_paths.len());
        let mut all_shard_tensors: Vec<BTreeMap<String, TensorSlice>> =
            Vec::with_capacity(shard_paths.len());
        let mut shard_metadata: Vec<BTreeMap<String, String>> =
            Vec::with_capacity(shard_paths.len());
        for (idx, shard_rel) in shard_paths.iter().enumerate() {
            let shard_path = parent_dir.join(shard_rel);
            if let Some(root) = canonical_root {
                check_within_dir(&shard_path, root)?;
            }
            let mut shard_map = BTreeMap::new();
            let mut shard_meta = BTreeMap::new();
            parse_single_safetensors(
                &shard_path,
                idx as u32,
                &mut files,
                &mut shard_map,
                &mut shard_meta,
            )?;
            shard_metadata.push(shard_meta);
            all_shard_tensors.push(shard_map);
        }

        let merged_metadata = if shard_metadata.len() > 1 {
            let mut merged = BTreeMap::new();
            for shard_meta in &shard_metadata {
                for (k, v) in shard_meta {
                    merged.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            Some(merged)
        } else {
            None
        };

        let mut tensors = BTreeMap::new();
        for (key, shard_rel) in key_to_shard {
            let shard_idx = shard_to_idx[&shard_rel];
            let slice = all_shard_tensors[shard_idx].get(&key).ok_or_else(|| {
                LoaderError::Checkpoint(format!(
                    "tensor {key:?} listed in index weight_map is missing from shard {:?}",
                    shard_rel.display()
                ))
            })?;
            tensors.insert(key, slice.clone());
        }

        Ok(Self {
            files,
            tensors,
            shard_metadata,
            merged_metadata,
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
        self.merged_metadata
            .as_ref()
            .unwrap_or(&self.shard_metadata[0])
    }

    /// Per-shard `__metadata__` tables aligned 1-to-1 with [`Self::files()`].
    #[must_use]
    pub fn shard_metadata(&self) -> &[BTreeMap<String, String>] {
        &self.shard_metadata
    }

    /// Read a tensor slice's exact bytes into a new CPU buffer after verifying
    /// file identity.
    pub fn read_slice_bytes(&self, slice: &TensorSlice) -> Result<Vec<u8>> {
        self.read_slice_bytes_bounded(slice, None)
    }

    /// Read a tensor slice's exact bytes, rejecting slices exceeding `max_bytes`
    /// before touching disk or allocating the destination buffer.
    pub fn read_slice_bytes_bounded(
        &self,
        slice: &TensorSlice,
        max_bytes: Option<u64>,
    ) -> Result<Vec<u8>> {
        if let Some(limit) = max_bytes
            && slice.nbytes > limit
        {
            return Err(LoaderError::InvalidArgument(format!(
                "slice byte size ({}) exceeds max_bytes limit ({limit})",
                slice.nbytes
            )));
        }
        let nbytes = usize::try_from(slice.nbytes).map_err(|_| {
            LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
        })?;
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "slice nbytes exceeds isize::MAX".into(),
            ));
        }
        if let Some(segs) = &slice.segments {
            let mut reads = Vec::with_capacity(segs.len());
            let mut dst_off = 0usize;
            for seg in segs.iter() {
                let seg_len = usize::try_from(seg.nbytes).map_err(|_| {
                    LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
                })?;
                let next_off = dst_off.checked_add(seg_len).ok_or_else(|| {
                    LoaderError::InvalidArgument("concatenated slice offset overflowed".into())
                })?;
                if next_off > nbytes {
                    return Err(LoaderError::InvalidArgument(format!(
                        "segment byte sum ({next_off}) exceeds slice nbytes ({nbytes})"
                    )));
                }
                if seg_len > 0 {
                    reads.push((seg.fp.as_ref(), &seg.layout, 0, dst_off, seg_len, true));
                }
                dst_off = next_off;
            }
            if dst_off != nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "segment byte sum ({dst_off}) != slice nbytes ({nbytes})"
                )));
            }
            let mut buf = vec![0u8; nbytes];
            if !reads.is_empty() {
                DirectFileReader::new(false).read_scatter_ranges(&mut buf, &reads)?;
            }
            return Ok(buf);
        }
        let fp = self.file(slice.file_id).ok_or_else(|| {
            LoaderError::InvalidArgument(format!("unknown file_id {}", slice.file_id))
        })?;
        let mut buf = vec![0u8; nbytes];
        DirectFileReader::new(false).read_layout(fp, &slice.layout, &mut buf)?;
        Ok(buf)
    }
}

/// JSON object deserializer that rejects duplicate keys instead of silently
/// overwriting earlier entries.
struct UniqueMap<V>(BTreeMap<String, V>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for UniqueMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct UniqueMapVisitor<V>(std::marker::PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for UniqueMapVisitor<V> {
            type Value = UniqueMap<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object with unique keys")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut map = BTreeMap::new();
                while let Some((key, val)) = access.next_entry::<String, V>()? {
                    if map.contains_key(&key) {
                        return Err(de::Error::custom(format!("duplicate JSON key {key:?}")));
                    }
                    map.insert(key, val);
                }
                Ok(UniqueMap(map))
            }
        }

        deserializer.deserialize_map(UniqueMapVisitor(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
struct ShardedIndexJson {
    weight_map: UniqueMap<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct ParsedSafetensorsHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorHeader>,
}

impl<'de> Deserialize<'de> for ParsedSafetensorsHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = ParsedSafetensorsHeader;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors JSON header object")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut access: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut metadata = BTreeMap::new();
                let mut tensors = BTreeMap::new();
                let mut seen_metadata = false;
                while let Some(key) = access.next_key::<String>()? {
                    if key == "__metadata__" {
                        if seen_metadata {
                            return Err(de::Error::custom("duplicate JSON key \"__metadata__\""));
                        }
                        seen_metadata = true;
                        if let Some(UniqueMap(m)) = access
                            .next_value::<Option<UniqueMap<String>>>()
                            .map_err(|e| {
                                de::Error::custom(format!("invalid safetensors __metadata__: {e}"))
                            })?
                        {
                            metadata = m;
                        }
                    } else {
                        if tensors.contains_key(&key) {
                            return Err(de::Error::custom(format!("duplicate JSON key {key:?}")));
                        }
                        let raw = access.next_value::<RawTensorHeader>().map_err(|e| {
                            de::Error::custom(format!("invalid tensor entry {key:?}: {e}"))
                        })?;
                        tensors.insert(key, raw);
                    }
                }
                Ok(ParsedSafetensorsHeader { metadata, tensors })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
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

fn validate_relative_shard_path(rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() || !rel.to_ascii_lowercase().ends_with(".safetensors") {
        return Err(LoaderError::Checkpoint(format!(
            "shard entry must be a relative .safetensors path: {rel:?}"
        )));
    }
    let mut normalized = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => normalized.push(seg),
            _ => {
                return Err(LoaderError::Checkpoint(format!(
                    "shard entry contains disallowed path component: {rel:?}"
                )));
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err(LoaderError::Checkpoint(format!(
            "shard entry must not be empty: {rel:?}"
        )));
    }
    Ok(normalized)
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
    out_metadata: &mut BTreeMap<String, String>,
) -> Result<()> {
    let mut file = open_regular_file(path)?;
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

    let parsed: ParsedSafetensorsHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| LoaderError::Checkpoint(format!("invalid safetensors header JSON: {e}")))?;
    out_metadata.extend(parsed.metadata);

    let payload_len = fp.len - data_base;
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(parsed.tensors.len());
    for (name, raw) in parsed.tensors {
        if raw.shape.len() > MAX_TENSOR_NDIM {
            return Err(LoaderError::Checkpoint(format!(
                "tensor {name:?} rank {} exceeds limit ({MAX_TENSOR_NDIM})",
                raw.shape.len()
            )));
        }
        let mut shape = Vec::with_capacity(raw.shape.len());
        let mut expected_elems = 1u64;
        for &d in &raw.shape {
            if d > i64::MAX as u64 {
                return Err(LoaderError::Checkpoint(format!(
                    "tensor {name:?} dimension {d} exceeds i64::MAX"
                )));
            }
            let dim = usize::try_from(d).map_err(|_| {
                LoaderError::Checkpoint(format!(
                    "tensor {name:?} dimension {d} exceeds addressable memory"
                ))
            })?;
            expected_elems = expected_elems.checked_mul(d).ok_or_else(|| {
                LoaderError::Checkpoint(format!("tensor {name:?} shape product overflowed"))
            })?;
            shape.push(dim);
        }
        // Validate ATen contiguous stride accumulation over trailing dims even when an
        // earlier dimension is 0 (e.g. `[0, 1<<62, 2]`), so PyTorch never overflows later.
        let mut stride_prod = 1u64;
        for &d in raw.shape.iter().skip(1).rev() {
            stride_prod = stride_prod.checked_mul(d.max(1)).ok_or_else(|| {
                LoaderError::Checkpoint(format!("tensor {name:?} contiguous stride overflowed"))
            })?;
            if stride_prod > i64::MAX as u64 {
                return Err(LoaderError::Checkpoint(format!(
                    "tensor {name:?} contiguous stride exceeds i64::MAX"
                )));
            }
        }
        let dtype = DType::parse_safetensors(&raw.dtype)?;
        let [rel_start, rel_end] = raw.data_offsets;
        if rel_start > rel_end || rel_end > payload_len {
            return Err(LoaderError::Checkpoint(format!(
                "tensor {name:?} data_offsets [{rel_start}, {rel_end}] out of payload bounds ({payload_len})"
            )));
        }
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
        spans.push((rel_start, rel_end));
        out_tensors.insert(
            name,
            TensorSlice {
                file_id,
                layout: SliceLayout::Contiguous {
                    offset: data_base + rel_start,
                },
                nbytes: actual_bytes,
                dtype,
                shape,
                segments: None,
            },
        );
    }

    spans.sort_unstable();
    let mut cursor = 0u64;
    for (s, e) in spans {
        if s != cursor {
            return Err(LoaderError::Checkpoint(format!(
                "safetensors data_offsets are not contiguous/disjoint at byte {cursor} (got [{s}, {e})) in {}",
                path.display()
            )));
        }
        cursor = e;
    }
    if cursor != payload_len {
        return Err(LoaderError::Checkpoint(format!(
            "safetensors data_offsets cover {cursor} bytes, expected full payload {payload_len} in {}",
            path.display()
        )));
    }

    files.push(fp);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        write_test_safetensors_with_meta(path, tensors, &[]);
    }

    fn write_test_safetensors_with_meta(
        path: &Path,
        tensors: &[(&str, &str, &[usize], &[u8])],
        metadata: &[(&str, &str)],
    ) {
        let mut header = serde_json::Map::new();
        if !metadata.is_empty() {
            let meta_obj: serde_json::Map<String, serde_json::Value> = metadata
                .iter()
                .map(|&(k, v)| (k.to_owned(), serde_json::Value::String(v.to_owned())))
                .collect();
            header.insert(
                "__metadata__".to_owned(),
                serde_json::Value::Object(meta_obj),
            );
        }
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

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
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

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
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
        assert_eq!(
            read_u16s(&reshaped_strided.narrow(0, 1, 1).unwrap()),
            vec![22, 23, 24, 25, 32, 33, 34, 35]
        );
        // Mid-chunk cut on reshaped strided slice is rejected cleanly.
        assert!(cols[1].reshape(&[8, 2]).unwrap().narrow(0, 1, 2).is_err());

        // 3-D dim=1 and dim=2 slicing.
        let d3_1 = r3d.narrow(1, 1, 2).unwrap();
        assert_eq!(d3_1.shape, vec![2, 2, 3]);
        assert_eq!(
            read_u16s(&d3_1),
            vec![3, 4, 5, 10, 11, 12, 23, 24, 25, 30, 31, 32]
        );

        // outer_elems == 1 narrow on reshaped Strided2D.
        let lead1 = cols[1]
            .reshape(&[1, 4, 4])
            .unwrap()
            .narrow(1, 1, 2)
            .unwrap();
        assert_eq!(read_u16s(&lead1), read_u16s(&c_then_r));
    }

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
    #[test]
    fn element_span_slice_helpers() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("model.safetensors");
        let mut payload = Vec::with_capacity(48);
        for r in 0u16..4 {
            for c in 0u16..6 {
                payload.extend_from_slice(&(r * 10 + c).to_le_bytes());
            }
        }
        write_test_safetensors(&p, &[("w", "U16", &[4, 6], &payload)]);
        let idx = SafetensorsIndex::open(&p, false).unwrap();
        let w = idx.get("w").unwrap();
        let read_u16s = |sl: &TensorSlice| -> Vec<u16> {
            idx.read_slice_bytes(sl)
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect()
        };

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

        // Full-axis no-op on Gather preserves layout.
        let g_noop = sp_gather.narrow(0, 0, 7).unwrap();
        assert_eq!(g_noop.layout, sp_gather.layout);
    }

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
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

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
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

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
    #[test]
    fn sharded_metadata_preserved_per_shard() {
        let dir = tempfile::tempdir().unwrap();
        let s0 = dir.path().join("shard-0.safetensors");
        let s1 = dir.path().join("shard-1.safetensors");
        write_test_safetensors_with_meta(
            &s0,
            &[("a", "U8", &[4], &[1, 2, 3, 4])],
            &[("piper_quantization", "v2"), ("shard", "0")],
        );
        write_test_safetensors_with_meta(
            &s1,
            &[("b", "U8", &[4], &[5, 6, 7, 8])],
            &[
                ("piper_quantization", "v2"),
                ("shard", "1"),
                ("extra", "ok"),
            ],
        );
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
        assert_eq!(
            idx.metadata().get("piper_quantization").map(String::as_str),
            Some("v2")
        );
        assert_eq!(idx.metadata().get("extra").map(String::as_str), Some("ok"));
        assert_eq!(idx.metadata().get("shard").map(String::as_str), Some("0"));
        assert_eq!(idx.files().len(), 2);
        assert_eq!(idx.shard_metadata().len(), 2);
        assert_eq!(
            idx.shard_metadata()[0].get("shard").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            idx.shard_metadata()[1].get("shard").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            idx.shard_metadata()[1].get("extra").map(String::as_str),
            Some("ok")
        );

        let a = idx.get("a").unwrap();
        assert_eq!(
            idx.read_slice_bytes_bounded(a, Some(4)).unwrap(),
            &[1, 2, 3, 4]
        );
        // Exceeding max_bytes rejects before touching disk (even after removing the file).
        std::fs::remove_file(&s0).unwrap();
        let err = idx.read_slice_bytes_bounded(a, Some(3)).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
    }

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
    #[test]
    fn sharded_order_dedup_and_malformed_metadata_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let s0 = sub.join("shard-00001.safetensors");
        let s1 = sub.join("shard-00002.safetensors");
        // Tensor "z" is in shard-00001 and "a" is in shard-00002; shard order must
        // follow normalized shard filenames (00001 before 00002), not tensor names!
        write_test_safetensors_with_meta(
            &s0,
            &[("z", "U8", &[2], &[1, 2]), ("y", "U8", &[2], &[3, 4])],
            &[("winner", "first")],
        );
        write_test_safetensors_with_meta(
            &s1,
            &[("a", "U8", &[2], &[5, 6])],
            &[("winner", "second")],
        );
        let idx_path = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &idx_path,
            serde_json::json!({
                "weight_map": {
                    "a": "sub/shard-00002.safetensors",
                    "z": "sub/shard-00001.safetensors",
                    "y": "sub//shard-00001.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let idx = SafetensorsIndex::open(&idx_path, false).unwrap();
        assert_eq!(idx.files().len(), 2);
        assert_eq!(idx.shard_metadata().len(), 2);
        assert!(idx.files()[0].path.ends_with("shard-00001.safetensors"));
        assert!(idx.files()[1].path.ends_with("shard-00002.safetensors"));
        assert_eq!(
            idx.metadata().get("winner").map(String::as_str),
            Some("first")
        );

        // Malformed __metadata__ (non-object and non-string value) must fail with Checkpoint.
        let write_raw_header = |path: &Path, header: serde_json::Value| {
            let hb = serde_json::to_vec(&header).unwrap();
            let mut f = File::create(path).unwrap();
            f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hb).unwrap();
            f.write_all(&[0u8; 4]).unwrap();
        };
        let null_meta = dir.path().join("null_meta.safetensors");
        write_raw_header(
            &null_meta,
            serde_json::json!({
                "__metadata__": null,
                "w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}
            }),
        );
        assert!(
            SafetensorsIndex::open(&null_meta, false)
                .unwrap()
                .metadata()
                .is_empty()
        );

        let bad_obj = dir.path().join("bad_obj.safetensors");
        write_raw_header(
            &bad_obj,
            serde_json::json!({
                "__metadata__": [1, 2],
                "w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}
            }),
        );
        assert!(matches!(
            SafetensorsIndex::open(&bad_obj, false),
            Err(LoaderError::Checkpoint(_))
        ));

        let bad_val = dir.path().join("bad_val.safetensors");
        write_raw_header(
            &bad_val,
            serde_json::json!({
                "__metadata__": {"k": 123},
                "w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}
            }),
        );
        assert!(matches!(
            SafetensorsIndex::open(&bad_val, false),
            Err(LoaderError::Checkpoint(_))
        ));
    }

    #[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
    #[test]
    fn rejects_duplicate_keys_invalid_offsets_extreme_shapes_and_supports_uppercase_index() {
        let dir = tempfile::tempdir().unwrap();
        let write_raw = |name: &str, header_json: &str, payload: &[u8]| -> PathBuf {
            let p = dir.path().join(name);
            let hb = header_json.as_bytes();
            let mut f = File::create(&p).unwrap();
            f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hb).unwrap();
            f.write_all(payload).unwrap();
            p
        };

        // Duplicate tensor key, duplicate __metadata__ key, and duplicate __metadata__ subkey.
        for (fname, hdr) in [
            (
                "dup_tensor.safetensors",
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
            ),
            (
                "dup_meta_top.safetensors",
                r#"{"__metadata__":{"k":"1"},"__metadata__":{"k":"2"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
            ),
            (
                "dup_meta_sub.safetensors",
                r#"{"__metadata__":{"k":"1","k":"2"},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
            ),
            // Overlapping spans, leading gap, interior gap, and trailing unclaimed bytes.
            (
                "overlap.safetensors",
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#,
            ),
            (
                "lead_gap.safetensors",
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#,
            ),
            (
                "mid_gap.safetensors",
                r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[4,6]}}"#,
            ),
            (
                "trailing.safetensors",
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
            ),
        ] {
            let payload_len = if fname == "dup_tensor.safetensors"
                || fname == "dup_meta_top.safetensors"
                || fname == "dup_meta_sub.safetensors"
            {
                4
            } else {
                6
            };
            let p = write_raw(fname, hdr, &vec![0u8; payload_len]);
            assert!(
                matches!(
                    SafetensorsIndex::open(&p, false),
                    Err(LoaderError::Checkpoint(_))
                ),
                "expected Checkpoint error for {fname}"
            );
        }

        // Duplicate key in sharded weight_map rejected.
        let shard = dir.path().join("SHARD.SAFETENSORS");
        write_test_safetensors(&shard, &[("w", "U8", &[4], &[1, 2, 3, 4])]);
        let dup_idx = dir.path().join("dup.safetensors.index.json");
        std::fs::write(
            &dup_idx,
            r#"{"weight_map":{"w":"SHARD.SAFETENSORS","w":"SHARD.SAFETENSORS"}}"#,
        )
        .unwrap();
        assert!(matches!(
            SafetensorsIndex::open(&dup_idx, false),
            Err(LoaderError::Checkpoint(_))
        ));

        // Case-folded .INDEX.JSON and .SAFETENSORS accepted.
        let upper_idx = dir.path().join("MODEL.SAFETENSORS.INDEX.JSON");
        std::fs::write(&upper_idx, r#"{"weight_map":{"w":"SHARD.SAFETENSORS"}}"#).unwrap();
        let opened = SafetensorsIndex::open(&upper_idx, false).unwrap();
        assert_eq!(
            opened.read_slice_bytes(opened.get("w").unwrap()).unwrap(),
            vec![1, 2, 3, 4]
        );

        // Extreme rank (> 64) and dim > i64::MAX fail closed with Checkpoint.
        let ones = vec![1u64; MAX_TENSOR_NDIM + 1];
        let rank_hdr = serde_json::json!({
            "w": {"dtype": "U8", "shape": ones, "data_offsets": [0, 1]}
        })
        .to_string();
        let rank_p = write_raw("rank65.safetensors", &rank_hdr, &[7]);
        assert!(matches!(
            SafetensorsIndex::open(&rank_p, false),
            Err(LoaderError::Checkpoint(_))
        ));

        let huge_dim = (i64::MAX as u64) + 1;
        let dim_hdr =
            format!(r#"{{"w":{{"dtype":"U8","shape":[0,{huge_dim}],"data_offsets":[0,0]}}}}"#);
        let dim_p = write_raw("huge_dim.safetensors", &dim_hdr, &[]);
        assert!(matches!(
            SafetensorsIndex::open(&dim_p, false),
            Err(LoaderError::Checkpoint(_))
        ));

        // Leading-zero shape whose trailing stride product overflows i64::MAX must fail closed.
        let stride_p = write_raw(
            "zero_stride_overflow.safetensors",
            r#"{"w":{"dtype":"U8","shape":[0,4611686018427387904,2],"data_offsets":[0,0]}}"#,
            &[],
        );
        assert!(matches!(
            SafetensorsIndex::open(&stride_p, false),
            Err(LoaderError::Checkpoint(_))
        ));

        // Unknown / duplicate unknown fields inside a tensor entry must fail closed.
        let unk_p = write_raw(
            "unknown_tensor_field.safetensors",
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"extra":1}}"#,
            &[0; 4],
        );
        assert!(matches!(
            SafetensorsIndex::open(&unk_p, false),
            Err(LoaderError::Checkpoint(_))
        ));

        // Unordered keys + zero-byte tensor covering [0, payload_len) are valid.
        let ok_hdr = r#"{"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"empty":{"dtype":"U8","shape":[0,4],"data_offsets":[0,0]}}"#;
        let ok_p = write_raw("zero_and_unordered.safetensors", ok_hdr, &[9, 8, 7, 6]);
        let ok_idx = SafetensorsIndex::open(&ok_p, false).unwrap();
        assert_eq!(ok_idx.len(), 2);
        assert_eq!(ok_idx.get("empty").unwrap().nbytes, 0);
    }

    #[cfg(unix)]
    #[cfg_attr(miri, ignore = "requires libc::mkfifo syscall")]
    #[test]
    fn fifo_paths_fail_immediately_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let mkfifo = |p: &Path| {
            let c = CString::new(p.as_os_str().as_bytes()).unwrap();
            // SAFETY: `c` is a live `CString`, so `c.as_ptr()` is a valid NUL-terminated
            // pathname pointer for the duration of the `mkfifo` call.
            let rc = unsafe { libc::mkfifo(c.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed for {}", p.display());
        };

        let fifo_st = dir.path().join("pipe.safetensors");
        let fifo_idx = dir.path().join("pipe.safetensors.index.json");
        mkfifo(&fifo_st);
        mkfifo(&fifo_idx);

        assert!(matches!(
            FileFingerprint::from_path(&fifo_st),
            Err(LoaderError::Checkpoint(_))
        ));
        assert!(matches!(
            SafetensorsIndex::open(&fifo_st, false),
            Err(LoaderError::Checkpoint(_))
        ));
        assert!(matches!(
            SafetensorsIndex::open(&fifo_idx, false),
            Err(LoaderError::Checkpoint(_))
        ));

        // Replacing a previously fingerprinted regular file with a FIFO also fails without hanging.
        let swapped = dir.path().join("swapped.safetensors");
        write_test_safetensors(&swapped, &[("w", "U8", &[4], &[1, 2, 3, 4])]);
        let fp = FileFingerprint::from_path(&swapped).unwrap();
        std::fs::remove_file(&swapped).unwrap();
        mkfifo(&swapped);
        let mut dst = [0u8; 4];
        for enable_direct in [true, false] {
            let reader = DirectFileReader::new(enable_direct);
            assert!(matches!(
                reader.read_exact_at(&fp, 0, &mut dst),
                Err(LoaderError::Checkpoint(_))
            ));
        }
    }

    #[test]
    fn cat_chained_dim1_narrow_and_strided_overlap_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("a.safetensors");
        let p2 = dir.path().join("b.safetensors");
        let a_bytes: Vec<u8> = (0..4 * 16).map(|x| x as u8).collect();
        let b_bytes: Vec<u8> = (100..100 + 4 * 16).map(|x| x as u8).collect();
        write_test_safetensors(&p1, &[("a", "U8", &[4, 16], &a_bytes)]);
        write_test_safetensors(&p2, &[("b", "U8", &[4, 16], &b_bytes)]);
        let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
        let idx2 = SafetensorsIndex::open(&p2, false).unwrap();
        let sa = idx1.get("a").unwrap();
        let sb = idx2.get("b").unwrap();

        // Chained dim=1 narrowing on concatenated multi-file slice matches dense oracle.
        let cat = TensorSlice::cat(&[(&idx1, sa), (&idx2, sb)], 0).unwrap();
        let chained = cat.narrow(1, 2, 10).unwrap().narrow(1, 3, 4).unwrap();
        assert_eq!(chained.shape, vec![8, 4]);
        let mut expected = Vec::new();
        for r in 0..4 {
            expected.extend_from_slice(&a_bytes[r * 16 + 5..r * 16 + 9]);
        }
        for r in 0..4 {
            expected.extend_from_slice(&b_bytes[r * 16 + 5..r * 16 + 9]);
        }
        assert_eq!(idx1.read_slice_bytes(&chained).unwrap(), expected);

        // Overlapping / zero-stride strided slice amplification must be rejected upfront.
        let tiny = sa.narrow(0, 0, 1).unwrap().narrow(1, 0, 1).unwrap();
        assert!(matches!(
            tiny.slice_strided_elems(0, 1, 0, 4, vec![4]),
            Err(LoaderError::InvalidArgument(_))
        ));
        assert!(matches!(
            sa.slice_strided_elems(0, 4, 2, 3, vec![12]),
            Err(LoaderError::InvalidArgument(_))
        ));
    }
}
