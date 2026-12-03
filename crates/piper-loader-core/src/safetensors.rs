use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::Deserialize;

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

/// Handle-free byte-range descriptor pointing into an indexed checkpoint file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorSlice {
    pub file_id: u32,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSlice {
    /// Logical element count across all dimensions.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Zero-copy contiguous dim-0 row slice (`[start .. start + len]`) for TP/EP sharding.
    pub fn narrow_dim0(&self, start: usize, len: usize) -> Result<Self> {
        let total_rows = *self.shape.first().ok_or_else(|| {
            LoaderError::InvalidArgument("cannot narrow dim 0 of a 0-D scalar tensor".into())
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            LoaderError::InvalidArgument("narrow_dim0 start + len overflowed".into())
        })?;
        if end > total_rows {
            return Err(LoaderError::InvalidArgument(format!(
                "narrow_dim0({start}, {len}) out of bounds for dim 0 size {total_rows}"
            )));
        }
        let inner_elems: u64 = self.shape[1..]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| LoaderError::InvalidArgument("shape element count overflowed".into()))?;
        let row_bytes = inner_elems
            .checked_mul(self.dtype.elem_bytes() as u64)
            .ok_or_else(|| LoaderError::InvalidArgument("row byte stride overflowed".into()))?;
        let byte_delta = (start as u64)
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("byte offset overflowed".into()))?;
        let new_offset = self
            .offset
            .checked_add(byte_delta)
            .ok_or_else(|| LoaderError::InvalidArgument("slice offset overflowed".into()))?;
        let new_nbytes = (len as u64)
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("slice nbytes overflowed".into()))?;
        let mut new_shape = self.shape.clone();
        new_shape[0] = len;
        Ok(Self {
            file_id: self.file_id,
            offset: new_offset,
            nbytes: new_nbytes,
            dtype: self.dtype,
            shape: new_shape,
        })
    }

    /// Split dim 0 into contiguous slices whose sizes sum to `shape[0]`.
    pub fn split_dim0(&self, sizes: &[usize]) -> Result<Vec<Self>> {
        let total_rows = *self.shape.first().ok_or_else(|| {
            LoaderError::InvalidArgument("cannot split dim 0 of a 0-D scalar tensor".into())
        })?;
        let sum: usize = sizes
            .iter()
            .try_fold(0usize, |acc, &s| acc.checked_add(s))
            .ok_or_else(|| LoaderError::InvalidArgument("split sizes overflowed".into()))?;
        if sum != total_rows {
            return Err(LoaderError::InvalidArgument(format!(
                "split sizes sum ({sum}) does not match dim 0 size ({total_rows})"
            )));
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut cursor = 0usize;
        for &sz in sizes {
            out.push(self.narrow_dim0(cursor, sz)?);
            cursor += sz;
        }
        Ok(out)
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
        let mut file = File::open(&fp.path)?;
        fp.verify_open_file(&file)?;
        file.seek(SeekFrom::Start(slice.offset))?;
        let mut buf = vec![0u8; slice.nbytes as usize];
        file.read_exact(&mut buf)?;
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
                offset: data_base + rel_start,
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

        let parts = w.split_dim0(&[1, 3]).unwrap();
        assert_eq!(parts[0].shape, vec![1, 3]);
        assert_eq!(parts[1].shape, vec![3, 3]);
        assert_eq!(idx.read_slice_bytes(&parts[0]).unwrap(), payload[..12]);
        assert_eq!(idx.read_slice_bytes(&parts[1]).unwrap(), payload[12..]);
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
