use std::io::Write;

use super::index::{MAX_JSON_DEPTH, MAX_TENSOR_NDIM, validate_json_depth};
use super::*;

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
    assert_eq!(w.read_bytes().unwrap(), payload);

    let parts = w.split(&[1, 3], 0).unwrap();
    assert_eq!(parts[0].shape, vec![1, 3]);
    assert_eq!(parts[1].shape, vec![3, 3]);
    assert!(parts[0].is_contiguous());
    assert!(parts[1].is_contiguous());
    assert_eq!(parts[0].read_bytes().unwrap(), payload[..12]);
    assert_eq!(parts[1].read_bytes().unwrap(), payload[12..]);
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
    assert_eq!(r3d.segments, w.segments);
    assert_eq!(r3d.read_bytes().unwrap(), payload);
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
    assert_ne!(d0_half.segments, d1_half.segments);

    let read_u16s = |sl: &FileTensor| -> Vec<u16> {
        sl.read_bytes()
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
    assert_eq!(c_then_r.segments, r_then_c.segments);

    let sub_col = cols[1].narrow(1, 1, 2).unwrap();
    assert_eq!(read_u16s(&sub_col), vec![3, 4, 13, 14, 23, 24, 33, 34]);

    // Narrowing dim=1 across a run boundary on a reshaped non-contiguous slice must fail loudly
    // instead of computing wrong offsets.
    let reshaped_strided = cols[1].reshape(&[2, 8]).unwrap();
    assert!(reshaped_strided.narrow(1, 3, 2).is_err());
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
    let read_u16s = |sl: &FileTensor| -> Vec<u16> {
        sl.read_bytes()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    };

    // Element-span helpers (SlotSpan, StridedSlotSpan, GatherSlotSpan).
    let sp_contig = w.slice_contiguous_elements(6, vec![2, 6]).unwrap();
    assert_eq!(
        read_u16s(&sp_contig),
        read_u16s(&w.narrow(0, 1, 2).unwrap())
    );

    let sp_strided = w.slice_strided_elements(2, 3, 6, 4, vec![4, 3]).unwrap();
    assert_eq!(
        read_u16s(&sp_strided),
        read_u16s(&w.narrow(1, 2, 3).unwrap())
    );

    let sp_gather = w
        .slice_gather_elements(&[1, 8, 19], &[2, 3, 2], vec![7])
        .unwrap();
    assert_eq!(read_u16s(&sp_gather), vec![1, 2, 12, 13, 14, 31, 32]);

    // Adjacent gather spans collapse automatically into Contiguous.
    let sp_adj = w.slice_gather_elements(&[2, 5], &[3, 4], vec![7]).unwrap();
    assert!(sp_adj.is_contiguous());
    assert_eq!(read_u16s(&sp_adj), vec![2, 3, 4, 5, 10, 11, 12]);

    // Uniform-stride gather collapses canonically into Strided2D!
    let sp_unif_gather = w
        .slice_gather_elements(&[2, 8, 14, 20], &[3, 3, 3, 3], vec![4, 3])
        .unwrap();
    assert_eq!(sp_unif_gather.segments, sp_strided.segments);

    // Full-axis no-op on Gather preserves layout.
    let g_noop = sp_gather.narrow(0, 0, 7).unwrap();
    assert_eq!(g_noop.segments, sp_gather.segments);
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
    assert_eq!(idx.get("a").unwrap().read_bytes().unwrap(), &[1, 2, 3, 4]);
    assert_eq!(idx.get("b").unwrap().read_bytes().unwrap(), &[5, 6, 7, 8]);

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
    assert!(validate_json_depth(deep.as_bytes(), MAX_JSON_DEPTH).is_err());

    let p = dir.path().join("mut.safetensors");
    write_test_safetensors(&p, &[("w", "U8", &[4], &[9, 8, 7, 6])]);
    let idx = SafetensorsIndex::open(&p, false).unwrap();
    let slice = idx.get("w").unwrap().clone();
    // Truncate/mutate the file on disk -> read_bytes must fail.
    std::fs::write(&p, b"short").unwrap();
    assert!(slice.read_bytes().is_err());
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
    assert_eq!(a.read_bytes_limited(Some(4)).unwrap(), &[1, 2, 3, 4]);
    // Exceeding max_bytes rejects before touching disk (even after removing the file).
    std::fs::remove_file(&s0).unwrap();
    let err = a.read_bytes_limited(Some(3)).unwrap_err();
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
    write_test_safetensors_with_meta(&s1, &[("a", "U8", &[2], &[5, 6])], &[("winner", "second")]);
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
        opened.get("w").unwrap().read_bytes().unwrap(),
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
        let reader = crate::direct_io::DirectFileReader::new(enable_direct);
        assert!(matches!(
            reader.read_exact_at(&fp, 0, &mut dst),
            Err(LoaderError::Checkpoint(_))
        ));
    }
}

#[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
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
    let cat = FileTensor::cat(&[sa, sb], 0).unwrap();
    assert_eq!(FileTensor::cat(&[sa], 0).unwrap(), *sa);
    assert_eq!(cat.narrow(0, 4, 4).unwrap(), *sb);
    assert_eq!(cat.files(), vec![p1.clone(), p2.clone()]);
    assert_eq!(cat.narrow(0, 4, 4).unwrap().files(), vec![p2.clone()]);
    let chained = cat.narrow(1, 2, 10).unwrap().narrow(1, 3, 4).unwrap();
    assert_eq!(chained.shape, vec![8, 4]);
    let mut expected = Vec::new();
    for r in 0..4 {
        expected.extend_from_slice(&a_bytes[r * 16 + 5..r * 16 + 9]);
    }
    for r in 0..4 {
        expected.extend_from_slice(&b_bytes[r * 16 + 5..r * 16 + 9]);
    }
    assert_eq!(chained.read_bytes().unwrap(), expected);

    // Overlapping / zero-stride strided slice amplification must be rejected upfront.
    let tiny = sa.narrow(0, 0, 1).unwrap().narrow(1, 0, 1).unwrap();
    assert!(matches!(
        tiny.slice_strided_elements(0, 1, 0, 4, vec![4]),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        sa.slice_strided_elements(0, 4, 2, 3, vec![12]),
        Err(LoaderError::InvalidArgument(_))
    ));
}

#[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
#[test]
fn unaligned_multi_shard_strided_narrow_produces_o_segments_not_o_chunks() {
    let dir = tempfile::tempdir().unwrap();
    // 126 rows × 16 bytes = 2016 bytes split across 2 shards at unaligned byte boundary 1005
    // (row 62 spans [992, 1008), crossing shard 0 [0, 1005) into shard 1 [1005, 2016)).
    let full: Vec<u8> = (0..2016usize)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8)
        .collect();
    let p0 = dir.path().join("s0.safetensors");
    let p1 = dir.path().join("s1.safetensors");
    write_test_safetensors(&p0, &[("a", "U8", &[1005], &full[..1005])]);
    write_test_safetensors(&p1, &[("b", "U8", &[1011], &full[1005..])]);

    let idx0 = SafetensorsIndex::open(&p0, false).unwrap();
    let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
    let combined = FileTensor::cat(&[idx0.get("a").unwrap(), idx1.get("b").unwrap()], 0)
        .unwrap()
        .reshape(&[126, 16])
        .unwrap();

    // Narrow columns [3..12) across 126 rows: row 62's slice [995, 1004) stays in shard 0,
    // while narrowing [6..15) makes row 62's slice [998, 1007) straddle the shard boundary!
    for (col_start, col_len) in [(3usize, 9usize), (6, 9), (0, 13), (12, 4)] {
        let narrowed = combined.narrow(1, col_start, col_len).unwrap();
        assert_eq!(narrowed.shape, vec![126, col_len]);
        assert!(
            narrowed.segments.len() <= 6,
            "expected O(segments) output segments for col [{col_start}..{}), got {}",
            col_start + col_len,
            narrowed.segments.len()
        );
        let mut expected = Vec::with_capacity(126 * col_len);
        for row in 0..126 {
            let base = row * 16;
            expected.extend_from_slice(&full[base + col_start..base + col_start + col_len]);
        }
        assert_eq!(narrowed.read_bytes().unwrap(), expected);
    }

    // Also test a 3-shard split where a tiny middle shard lies completely inside a single row chunk
    // OR completely inside the skipped gap between chunks.
    let p_a = dir.path().join("tiny_a.safetensors");
    let p_b = dir.path().join("tiny_b.safetensors");
    let p_c = dir.path().join("tiny_c.safetensors");
    // Row 0 = [0..16), gap/cols: narrow(1, 2, 6) takes [2..8), [18..24), ...
    // Put tiny shard b at [4..6) (inside row 0's kept chunk) and test both kept and gap hits.
    write_test_safetensors(&p_a, &[("a", "U8", &[4], &full[..4])]);
    write_test_safetensors(&p_b, &[("b", "U8", &[2], &full[4..6])]);
    write_test_safetensors(&p_c, &[("c", "U8", &[2010], &full[6..])]);
    let ia = SafetensorsIndex::open(&p_a, false).unwrap();
    let ib = SafetensorsIndex::open(&p_b, false).unwrap();
    let ic = SafetensorsIndex::open(&p_c, false).unwrap();
    let three = FileTensor::cat(
        &[
            ia.get("a").unwrap(),
            ib.get("b").unwrap(),
            ic.get("c").unwrap(),
        ],
        0,
    )
    .unwrap()
    .reshape(&[126, 16])
    .unwrap();

    // Case 1: tiny_b [4..6) lies completely inside row 0's kept chunk [2..8).
    let in_chunk = three.narrow(1, 2, 6).unwrap();
    assert!(in_chunk.segments.len() <= 9);
    let mut exp_in = Vec::with_capacity(126 * 6);
    for row in 0..126 {
        exp_in.extend_from_slice(&full[row * 16 + 2..row * 16 + 8]);
    }
    assert_eq!(in_chunk.read_bytes().unwrap(), exp_in);

    // Case 2: tiny_b [4..6) lies completely inside the skipped gap for cols [8..14).
    let in_gap = three.narrow(1, 8, 6).unwrap();
    assert!(in_gap.segments.len() <= 9);
    let mut exp_gap = Vec::with_capacity(126 * 6);
    for row in 0..126 {
        exp_gap.extend_from_slice(&full[row * 16 + 8..row * 16 + 14]);
    }
    assert_eq!(in_gap.read_bytes().unwrap(), exp_gap);
}

#[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
#[test]
fn file_tensor_unbind_strided_delegation_and_index_iter() {
    let dir = tempfile::tempdir().unwrap();
    let s0 = dir.path().join("s0.safetensors");
    let s1 = dir.path().join("s1.safetensors");
    let payload: Vec<u8> = (0u8..24).collect();
    write_test_safetensors(&s0, &[("w", "U8", &[2, 3, 4], &payload)]);
    write_test_safetensors(&s1, &[("v", "U8", &[4], &[10, 20, 30, 40])]);
    let idx_path = dir.path().join("model.safetensors.index.json");
    std::fs::write(
        &idx_path,
        serde_json::json!({
            "weight_map": {
                "w": "s0.safetensors",
                "v": "s1.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();

    let idx = SafetensorsIndex::open(&idx_path, false).unwrap();
    let items: Vec<(&str, &FileTensor)> = idx.iter().collect();
    assert_eq!(
        items.iter().map(|&(k, _)| k).collect::<Vec<_>>(),
        vec!["v", "w"]
    );
    assert_eq!(items[0].1, idx.get("v").unwrap());
    assert_eq!(items[1].1, idx.get("w").unwrap());

    let w = idx.get("w").unwrap();
    // Unbind dim=0 -> 2 contiguous [3, 4] tensors.
    let u0 = w.unbind(0).unwrap();
    assert_eq!(u0.len(), 2);
    assert_eq!(u0[0].shape, vec![3, 4]);
    assert_eq!(u0[0].read_bytes().unwrap(), payload[..12]);
    assert_eq!(u0[1].read_bytes().unwrap(), payload[12..]);

    // Unbind negative dim=-1 -> 4 strided [2, 3] tensors.
    let u_last = w.unbind(-1).unwrap();
    assert_eq!(u_last.len(), 4);
    for (col, part) in u_last.iter().enumerate() {
        assert_eq!(part.shape, vec![2, 3]);
        let expected: Vec<u8> = (0..6).map(|r| payload[r * 4 + col]).collect();
        assert_eq!(part.read_bytes().unwrap(), expected);
    }

    // 1-D unbind -> 0-D scalar tensors; unbinding a 0-D scalar errors.
    let v = idx.get("v").unwrap();
    let scalars = v.unbind(0).unwrap();
    assert_eq!(scalars.len(), 4);
    assert_eq!(scalars[2].shape, Vec::<usize>::new());
    assert_eq!(scalars[2].read_bytes().unwrap(), vec![30]);
    assert!(scalars[0].unbind(0).is_err());

    // Empty dim unbind returns empty Vec; empty narrow produces canonical offset 0.
    let empty = w.narrow(0, 0, 0).unwrap();
    assert_eq!(empty.offset(), 0);
    assert!(empty.unbind(0).unwrap().is_empty());
    assert_eq!(empty.unbind(1).unwrap().len(), 3);

    // slice_strided_elements delegates single-chunk and unit-stride to contiguous slicing.
    let single_chunk = w.slice_strided_elements(4, 8, 12, 1, vec![2, 4]).unwrap();
    assert!(single_chunk.is_contiguous());
    assert_eq!(single_chunk.read_bytes().unwrap(), payload[4..12]);

    let unit_stride = w.slice_strided_elements(4, 4, 4, 3, vec![3, 4]).unwrap();
    assert!(unit_stride.is_contiguous());
    assert_eq!(unit_stride.read_bytes().unwrap(), payload[4..16]);
}

#[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
#[test]
fn file_tensor_stack_and_gather_collapse() {
    let dir = tempfile::tempdir().unwrap();
    let s0 = dir.path().join("s0.safetensors");
    let s1 = dir.path().join("s1.safetensors");
    let p0: Vec<u8> = (0u8..12).collect();
    let p1: Vec<u8> = (100u8..112).collect();
    write_test_safetensors(&s0, &[("a", "U8", &[3, 4], &p0), ("c", "U8", &[2, 6], &p0)]);
    write_test_safetensors(
        &s1,
        &[("b", "U8", &[3, 4], &p1), ("f", "F32", &[3, 1], &p1)],
    );

    let i0 = SafetensorsIndex::open(&s0, false).unwrap();
    let i1 = SafetensorsIndex::open(&s1, false).unwrap();
    let a = i0.get("a").unwrap();
    let b = i1.get("b").unwrap();

    // Multi-file stack at dim=0 and negative dim=-3.
    let stacked = FileTensor::stack(&[a, b], 0).unwrap();
    assert_eq!(stacked.shape, vec![2, 3, 4]);
    assert_eq!(stacked.nbytes, 24);
    assert_eq!(stacked.files(), vec![s0.clone(), s1.clone()]);
    let mut expected = p0.clone();
    expected.extend_from_slice(&p1);
    assert_eq!(stacked.read_bytes().unwrap(), expected);
    assert_eq!(FileTensor::stack(&[a, b], -3).unwrap(), stacked);

    // Adjacent unbind + stack round-trips back to a single contiguous segment!
    let unbound = stacked.narrow(0, 0, 1).unwrap().reshape(&[3, 4]).unwrap();
    let rows = unbound.unbind(0).unwrap();
    let refs: Vec<&FileTensor> = rows.iter().collect();
    let restacked = FileTensor::stack(&refs, 0).unwrap();
    assert!(restacked.is_contiguous());
    assert_eq!(restacked.shape, vec![3, 4]);
    assert_eq!(restacked.read_bytes().unwrap(), p0);

    // 0-D scalar stacking works at dim=0 and dim=-1.
    let scalar0 = a
        .narrow(0, 0, 1)
        .unwrap()
        .narrow(1, 0, 1)
        .unwrap()
        .reshape(&[])
        .unwrap();
    let scalar1 = b
        .narrow(0, 0, 1)
        .unwrap()
        .narrow(1, 0, 1)
        .unwrap()
        .reshape(&[])
        .unwrap();
    let vec_from_scalars = FileTensor::stack(&[&scalar0, &scalar1], -1).unwrap();
    assert_eq!(vec_from_scalars.shape, vec![2]);
    assert_eq!(vec_from_scalars.read_bytes().unwrap(), vec![0, 100]);

    // Validation errors: empty, non-zero axis, shape mismatch, dtype mismatch.
    assert!(matches!(
        FileTensor::stack(&[], 0),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        FileTensor::stack(&[a, b], 1),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        FileTensor::stack(&[a, b], -4),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        FileTensor::stack(&[a, i0.get("c").unwrap()], 0),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        FileTensor::stack(&[a, &i1.get("f").unwrap().reshape(&[3, 1]).unwrap()], 0),
        Err(LoaderError::InvalidArgument(_))
    ));
    assert!(matches!(
        FileTensor::stack(
            &[
                &a.reshape(&[3, 1, 4])
                    .unwrap()
                    .narrow(2, 0, 1)
                    .unwrap()
                    .reshape(&[3, 1])
                    .unwrap(),
                i1.get("f").unwrap()
            ],
            0
        ),
        Err(LoaderError::InvalidArgument(_))
    ));

    // SliceLayout::gather canonicalization without fallback_offset.
    assert_eq!(
        SliceLayout::gather([]),
        SliceLayout::Contiguous { offset: 0 }
    );
    assert_eq!(
        SliceLayout::gather([(50, 0), (12, 8)]),
        SliceLayout::Contiguous { offset: 12 }
    );
    assert_eq!(
        SliceLayout::gather([(10, 4), (20, 4), (30, 4)]),
        SliceLayout::Strided2D {
            offset: 10,
            run_bytes: 4,
            stride_bytes: 10,
            num_runs: 3,
        }
    );
}

#[cfg_attr(miri, ignore = "opens safetensors files with O_NONBLOCK")]
#[test]
fn strided2d_single_run_subslice_multi_row_stride_and_gather_symmetry() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = dir.path().join("s0.safetensors");
    let p1 = dir.path().join("s1.safetensors");
    // [4, 6] U16 tensor (element = r * 10 + c) and [2, 6] U16 tensor (element = 100 + r * 10 + c).
    let mut payload0 = Vec::with_capacity(48);
    for r in 0u16..4 {
        for c in 0u16..6 {
            payload0.extend_from_slice(&(r * 10 + c).to_le_bytes());
        }
    }
    let mut payload1 = Vec::with_capacity(24);
    for r in 0u16..2 {
        for c in 0u16..6 {
            payload1.extend_from_slice(&(100 + r * 10 + c).to_le_bytes());
        }
    }
    write_test_safetensors(&p0, &[("w0", "U16", &[4, 6], &payload0)]);
    write_test_safetensors(&p1, &[("w1", "U16", &[2, 6], &payload1)]);
    let idx0 = SafetensorsIndex::open(&p0, false).unwrap();
    let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
    let w0 = idx0.get("w0").unwrap();
    let w1 = idx1.get("w1").unwrap();
    let read_u16s = |sl: &FileTensor| -> Vec<u16> {
        sl.read_bytes()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect()
    };

    let n0 = w0.narrow(1, 2, 4).unwrap(); // [4, 4] Strided2D
    let n1 = w1.narrow(1, 2, 4).unwrap(); // [2, 4] Strided2D

    // 1. Single-run interior sub-slices on Strided2D (`num_runs == 1` and contiguous sub-run).
    let single_run = n0.slice_strided_elements(1, 2, 4, 1, vec![1, 2]).unwrap();
    assert!(single_run.is_contiguous());
    assert_eq!(read_u16s(&single_run), vec![3, 4]);
    let interior_row2 = n0.slice_contiguous_elements(9, vec![2]).unwrap();
    assert!(interior_row2.is_contiguous());
    assert_eq!(read_u16s(&interior_row2), vec![23, 24]);
    // Crossing a run boundary without aligning to full runs is still rejected.
    assert!(n0.slice_contiguous_elements(2, vec![4]).is_err());

    // 2. `cat` of two Strided2D tensors where `full_count == 1` lands in a Strided2D segment
    //    (e.g. 4 full runs in `n0` + 1 full run in `n1`).
    let cat = FileTensor::cat(&[&n0, &n1], 0).unwrap(); // [6, 4]
    let cat_five = cat.narrow(0, 0, 5).unwrap().narrow(1, 1, 2).unwrap();
    assert_eq!(cat_five.shape, vec![5, 2]);
    assert_eq!(
        read_u16s(&cat_five),
        vec![3, 4, 13, 14, 23, 24, 33, 34, 103, 104]
    );
    let cat_straddle = cat.narrow(0, 3, 2).unwrap().narrow(1, 1, 2).unwrap();
    assert_eq!(read_u16s(&cat_straddle), vec![33, 34, 103, 104]);

    // 3. Multi-row-stride narrows on reshaped Strided2D (`stride_bytes.is_multiple_of(base_run)`).
    let multi_row_3d = n0.reshape(&[2, 2, 4]).unwrap().narrow(1, 0, 1).unwrap();
    assert_eq!(multi_row_3d.shape, vec![2, 1, 4]);
    assert_eq!(read_u16s(&multi_row_3d), vec![2, 3, 4, 5, 22, 23, 24, 25]);
    let multi_row_inner = n0.reshape(&[2, 8]).unwrap().narrow(1, 1, 2).unwrap();
    assert_eq!(multi_row_inner.shape, vec![2, 2]);
    assert_eq!(read_u16s(&multi_row_inner), vec![3, 4, 23, 24]);
    // Genuine cross-run cuts and sub-run strides are still rejected.
    assert!(n0.reshape(&[2, 8]).unwrap().narrow(1, 3, 2).is_err());
    assert!(n0.reshape(&[8, 2]).unwrap().narrow(1, 0, 1).is_err());

    // 4. `slice_gather_elements` symmetry: 1-segment Strided2D and 1-segment Gather work
    //    identically to >= 2-segment tensors.
    let gather_from_strided = n0
        .slice_gather_elements(&[0, 5, 12], &[4, 2, 4], vec![10])
        .unwrap();
    assert_eq!(
        read_u16s(&gather_from_strided),
        vec![2, 3, 4, 5, 13, 14, 32, 33, 34, 35]
    );
    assert!(n0.slice_gather_elements(&[2], &[4], vec![4]).is_err());

    let base_gather = w0
        .slice_gather_elements(&[1, 8, 19], &[2, 3, 2], vec![7])
        .unwrap();
    let gather_from_gather = base_gather
        .slice_gather_elements(&[1, 4], &[3, 2], vec![5])
        .unwrap();
    assert_eq!(read_u16s(&gather_from_gather), vec![2, 12, 13, 14, 31]);

    // 5. Overlapping / zero-stride gathers stay `Gather` (never Strided2D with stride < run),
    //    and degenerate 0-element shapes with large non-zero dims compute `numel() == 0` safely.
    let repeated = w0
        .slice_gather_elements(&[0, 0], &[4, 4], vec![2, 4])
        .unwrap();
    assert!(matches!(
        repeated.segments[0].layout,
        SliceLayout::Gather { .. }
    ));
    assert_eq!(read_u16s(&repeated), vec![0, 1, 2, 3, 0, 1, 2, 3]);
    let zero_part = FileTensor {
        segments: std::sync::Arc::clone(&w0.segments),
        nbytes: 0,
        dtype: DType::U16,
        shape: vec![1usize << 62, 0],
    };
    let stacked_zero =
        FileTensor::stack(&[&zero_part, &zero_part, &zero_part, &zero_part], 0).unwrap();
    assert_eq!(stacked_zero.numel(), 0);
    assert_eq!(stacked_zero.narrow(0, 1, 2).unwrap().numel(), 0);
}
