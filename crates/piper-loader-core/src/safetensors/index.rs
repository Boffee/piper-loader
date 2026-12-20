use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use serde::de::{self, Deserializer, MapAccess, Visitor};

use super::layout::{FileSegment, SliceLayout};
use super::slice::TensorSlice;
use super::{DType, FileFingerprint, open_regular_file};
use crate::error::{LoaderError, Result};

/// Maximum permitted `.safetensors` JSON header size (100 MiB).
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Maximum permitted JSON nesting depth before delegating to `serde_json`.
pub(super) const MAX_JSON_DEPTH: usize = 32;

/// Maximum permitted tensor rank (matches PyTorch ATen `MAX_DIMS`).
pub(super) const MAX_TENSOR_NDIM: usize = 64;

/// Handle-free index over one `.safetensors` file or a sharded `*.safetensors.index.json`.
#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    files: Vec<Arc<FileFingerprint>>,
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
            parse_single_safetensors(path, &mut files, &mut tensors, &mut metadata)?;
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
        for shard_rel in &shard_paths {
            let shard_path = parent_dir.join(shard_rel);
            if let Some(root) = canonical_root {
                check_within_dir(&shard_path, root)?;
            }
            let mut shard_map = BTreeMap::new();
            let mut shard_meta = BTreeMap::new();
            parse_single_safetensors(&shard_path, &mut files, &mut shard_map, &mut shard_meta)?;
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
    pub fn files(&self) -> &[Arc<FileFingerprint>] {
        &self.files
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

pub(super) fn check_json_depth(bytes: &[u8], max_depth: usize) -> Result<()> {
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
    files: &mut Vec<Arc<FileFingerprint>>,
    out_tensors: &mut BTreeMap<String, TensorSlice>,
    out_metadata: &mut BTreeMap<String, String>,
) -> Result<()> {
    let mut file = open_regular_file(path)?;
    let fp = Arc::new(FileFingerprint::from_open_file(path.to_path_buf(), &file)?);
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
                segments: Arc::from([FileSegment {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous {
                        offset: data_base + rel_start,
                    },
                    nbytes: actual_bytes,
                }]),
                nbytes: actual_bytes,
                dtype,
                shape,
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
