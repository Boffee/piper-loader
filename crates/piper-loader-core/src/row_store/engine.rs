use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_ops};
use crate::direct_io::check_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

const STACK_DEDUP_LIMIT: usize = 32;
pub(super) const MAX_FIELDS: usize = 64;

fn validate_disjoint_ranges(ranges: &[(usize, usize)]) -> Result<()> {
    if ranges.len() <= 1 {
        return Ok(());
    }
    let mut spans = Vec::with_capacity(ranges.len());
    for &(start, len) in ranges {
        if len == 0 {
            continue;
        }
        let end = start
            .checked_add(len)
            .ok_or_else(|| LoaderError::InvalidArgument("destination range overflowed".into()))?;
        spans.push((start, end));
    }
    check_disjoint_ranges(&mut spans, "row_store_gather")
}

#[derive(Debug, Clone)]
pub(super) struct ShardEntry {
    start_row: u64,
    end_row: u64,
    file_idx: u32,
    base_offset: u64,
    row_stride_bytes: u64,
}

fn with_deduped<R>(
    indices: &[u64],
    f: impl FnOnce(&[(u64, usize)], &[(usize, usize)]) -> Result<R>,
) -> Result<R> {
    if indices.len() <= 1 {
        let single = indices.first().map(|&r| [(r, 0usize)]);
        return f(single.as_ref().map_or(&[], |s| s.as_slice()), &[]);
    }
    if indices.len() <= STACK_DEDUP_LIMIT {
        let mut unique = [(0u64, 0usize); STACK_DEDUP_LIMIT];
        let mut dups = [(0usize, 0usize); STACK_DEDUP_LIMIT];
        let (mut nu, mut nd) = (0usize, 0usize);
        for (pos, &row_id) in indices.iter().enumerate() {
            if let Some(&(_, src_pos)) = unique[..nu].iter().find(|&&(r, _)| r == row_id) {
                dups[nd] = (src_pos, pos);
                nd += 1;
            } else {
                unique[nu] = (row_id, pos);
                nu += 1;
            }
        }
        return f(&unique[..nu], &dups[..nd]);
    }
    let mut seen: HashMap<u64, usize> = HashMap::new();
    seen.try_reserve(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("dedup map allocation failed".into()))?;
    let mut unique: Vec<(u64, usize)> = Vec::new();
    unique
        .try_reserve(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("dedup list allocation failed".into()))?;
    let mut dups: Vec<(usize, usize)> = Vec::new();
    for (pos, &row_id) in indices.iter().enumerate() {
        if let Some(&src_pos) = seen.get(&row_id) {
            dups.try_reserve(1)
                .map_err(|_| LoaderError::InvalidArgument("dedup list allocation failed".into()))?;
            dups.push((src_pos, pos));
        } else {
            seen.insert(row_id, pos);
            unique.push((row_id, pos));
        }
    }
    f(&unique, &dups)
}

pub(super) struct FieldSpec {
    pub(super) row_bytes: usize,
    pub(super) cache_offset: usize,
    pub(super) shards: Vec<ShardEntry>,
}

impl FieldSpec {
    #[inline]
    fn resolve_row(&self, row_id: u64) -> (u32, u64) {
        let shard = if self.shards.len() == 1 {
            &self.shards[0]
        } else {
            let idx = self.shards.partition_point(|s| s.end_row <= row_id);
            &self.shards[idx]
        };
        let off = shard.base_offset + (row_id - shard.start_row) * shard.row_stride_bytes;
        (shard.file_idx, off)
    }
}

pub(super) struct TableSpec {
    pub(super) fields: Vec<FieldSpec>,
    pub(super) field_row_bytes: Vec<usize>,
    pub(super) row_bytes: usize,
    pub(super) total_rows: u64,
    pub(super) cache_group: Option<usize>,
    pub(super) cache_base_row: u64,
}

impl TableSpec {
    pub(super) fn validate_i64_indices(&self, indices: &[i64]) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        out.try_reserve_exact(indices.len())
            .map_err(|_| LoaderError::InvalidArgument("index copy allocation failed".into()))?;
        for &idx in indices {
            if idx < 0 || (idx as u64) >= self.total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {idx} out of bounds for {} rows",
                    self.total_rows
                )));
            }
            out.push(idx as u64);
        }
        Ok(out)
    }

    fn validate_u64_indices(&self, indices: &[u64]) -> Result<()> {
        for &idx in indices {
            if idx >= self.total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {idx} out of bounds for {} rows",
                    self.total_rows
                )));
            }
        }
        Ok(())
    }

    fn push_row_misses(
        &self,
        row_id: u64,
        dst_pos: usize,
        field_dst_offsets: &[usize],
        misses: &mut Vec<MissTask>,
    ) -> Result<()> {
        misses
            .try_reserve(self.fields.len())
            .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
        for (f, field) in self.fields.iter().enumerate() {
            let (file_idx, offset) = field.resolve_row(row_id);
            misses.push(MissTask {
                file_idx,
                offset,
                len: field.row_bytes,
                dst_offset: field_dst_offsets[f] + dst_pos * field.row_bytes,
            });
        }
        Ok(())
    }
}

struct ProbeMisses {
    rows: Vec<(u64, usize)>,
    tasks: Vec<MissTask>,
}

pub(super) struct TableGatherEngine {
    pub(super) tables: Vec<TableSpec>,
    // Field order matters: `async_reader` drops BEFORE `files` so any io_uring registered FDs
    // unregister while `OpenedShardFile` descriptors are still open.
    pub(super) async_reader: AsyncPageReader,
    pub(super) files: Arc<[OpenedShardFile]>,
    pub(super) caches: Vec<Mutex<S3FifoRowCache>>,
    pub(super) disk_reads: AtomicU64,
    pub(super) io_ops: AtomicU64,
    pub(super) deduped_rows: AtomicU64,
}

impl TableGatherEngine {
    #[inline]
    pub(super) fn table(&self, table_id: usize) -> Result<&TableSpec> {
        self.tables.get(table_id).ok_or_else(|| {
            LoaderError::InvalidArgument(format!(
                "table_id {table_id} out of range for {} tables",
                self.tables.len()
            ))
        })
    }

    fn probe_cache_into(
        &self,
        table: &TableSpec,
        items: &[(u64, usize)],
        dst: &mut [u8],
        field_dst_offsets: &[usize],
    ) -> Result<ProbeMisses> {
        let mut rows = Vec::new();
        let mut tasks = Vec::new();
        if let Some(group_idx) = table.cache_group {
            let mut cache = self.caches[group_idx].lock();
            for &(row_id, dst_pos) in items {
                let key = table.cache_base_row + row_id;
                if let Some(cached) = cache.get_slice(key) {
                    for (f, field) in table.fields.iter().enumerate() {
                        let dst_off = field_dst_offsets[f] + dst_pos * field.row_bytes;
                        let src_off = field.cache_offset;
                        dst[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&cached[src_off..src_off + field.row_bytes]);
                    }
                } else {
                    rows.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    rows.push((row_id, dst_pos));
                    table.push_row_misses(row_id, dst_pos, field_dst_offsets, &mut tasks)?;
                }
            }
        } else {
            rows.try_reserve_exact(items.len())
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            let total_misses = items
                .len()
                .checked_mul(table.fields.len())
                .ok_or_else(|| LoaderError::InvalidArgument("miss count overflowed".into()))?;
            tasks
                .try_reserve_exact(total_misses)
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            for &(row_id, dst_pos) in items {
                rows.push((row_id, dst_pos));
                table.push_row_misses(row_id, dst_pos, field_dst_offsets, &mut tasks)?;
            }
        }
        Ok(ProbeMisses { rows, tasks })
    }

    pub(super) fn gather_packed(
        &self,
        table_id: usize,
        indices: &[u64],
        dst: &mut [u8],
        field_dst_offsets: &[usize],
    ) -> Result<()> {
        let table = self.table(table_id)?;
        if field_dst_offsets.len() != table.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "field_dst_offsets length {} != expected {}",
                field_dst_offsets.len(),
                table.fields.len()
            )));
        }
        table.validate_u64_indices(indices)?;
        let mut ranges = Vec::with_capacity(table.fields.len());
        for (f, field) in table.fields.iter().enumerate() {
            let need = indices.len().checked_mul(field.row_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("gather output size overflowed".into())
            })?;
            let end = field_dst_offsets[f].checked_add(need).ok_or_else(|| {
                LoaderError::InvalidArgument("gather destination offset overflowed".into())
            })?;
            if end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {f} destination range [{}..{end}) exceeds buffer length {}",
                    field_dst_offsets[f],
                    dst.len()
                )));
            }
            ranges.push((field_dst_offsets[f], need));
        }
        validate_disjoint_ranges(&ranges)?;
        if indices.is_empty() {
            return Ok(());
        }

        with_deduped(indices, |unique, dups| {
            let probed = self.probe_cache_into(table, unique, dst, field_dst_offsets)?;
            self.read_misses(table, &probed.rows, probed.tasks, dst, field_dst_offsets)?;
            if !dups.is_empty() {
                for (f, field) in table.fields.iter().enumerate() {
                    let base = field_dst_offsets[f];
                    let rb = field.row_bytes;
                    for &(src_pos, dst_pos) in dups {
                        let src_off = base + src_pos * rb;
                        dst.copy_within(src_off..src_off + rb, base + dst_pos * rb);
                    }
                }
                self.deduped_rows
                    .fetch_add(dups.len() as u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn read_misses(
        &self,
        table: &TableSpec,
        missed_rows: &[(u64, usize)],
        mut misses: Vec<MissTask>,
        dst: &mut [u8],
        field_dst_offsets: &[usize],
    ) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|m| (m.file_idx, m.offset));
        }

        let ops = plan_read_ops(&misses)?;
        self.async_reader
            .read_ops(&self.files, &ops, &misses, dst)?;

        self.disk_reads
            .fetch_add(missed_rows.len() as u64, Ordering::Relaxed);
        self.io_ops.fetch_add(ops.len() as u64, Ordering::Relaxed);

        if let Some(group_idx) = table.cache_group {
            let mut cache = self.caches[group_idx].lock();
            for &(row_id, dst_pos) in missed_rows {
                let key = table.cache_base_row + row_id;
                cache.insert_with(key, |slot_buf| {
                    for (f, field) in table.fields.iter().enumerate() {
                        let src_off = field_dst_offsets[f] + dst_pos * field.row_bytes;
                        let dst_off = field.cache_offset;
                        slot_buf[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&dst[src_off..src_off + field.row_bytes]);
                    }
                });
            }
        }
        Ok(())
    }

    pub(super) fn clear_caches(&self) {
        for cache in &self.caches {
            cache.lock().clear();
        }
    }

    pub(super) fn aggregate_cache_stats(&self) -> RowCacheStats {
        let mut total = RowCacheStats::default();
        for cache in &self.caches {
            let st = cache.lock().stats();
            total.max_cached_rows += st.max_cached_rows;
            total.num_cached_rows += st.num_cached_rows;
            total.hits += st.hits;
            total.misses += st.misses;
            total.evictions += st.evictions;
        }
        total
    }
}

pub(super) struct ParsedField {
    pub(super) row_bytes: usize,
    pub(super) total_rows: u64,
    pub(super) shards: Vec<ShardEntry>,
}

pub(super) fn parse_field_slice(
    slice: &FileTensor,
    direct_io: bool,
    file_map: &mut HashMap<FileFingerprint, u32>,
    opened_files: &mut Vec<OpenedShardFile>,
) -> Result<ParsedField> {
    if slice.shape.is_empty() {
        return Err(LoaderError::InvalidArgument(
            "slices must have ndim >= 1".into(),
        ));
    }
    let row_bytes = slice.shape[1..]
        .iter()
        .try_fold(slice.dtype.elem_bytes(), |acc, &d| acc.checked_mul(d))
        .filter(|&b| b > 0 && b <= isize::MAX as usize)
        .ok_or_else(|| LoaderError::InvalidArgument("invalid or overflowing row shape".into()))?;

    let mut shard_entries: Vec<ShardEntry> = Vec::with_capacity(slice.segments.len());
    let mut total_rows = 0u64;
    for seg in slice.segments.iter() {
        if !seg.nbytes.is_multiple_of(row_bytes as u64) {
            return Err(LoaderError::InvalidArgument(
                "slice segments must align to whole dim-0 rows".into(),
            ));
        }
        let seg_rows = seg.nbytes / (row_bytes as u64);
        let (base_offset, row_stride_bytes) = match &seg.layout {
            SliceLayout::Contiguous { offset } => (*offset, row_bytes as u64),
            SliceLayout::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
                num_chunks,
            } if *chunk_bytes == row_bytes && *num_chunks as u64 == seg_rows => {
                (*offset, *stride_bytes)
            }
            _ => {
                return Err(LoaderError::InvalidArgument(
                    "slice must be row-contiguous (contiguous or dim-1 strided 2-D)".into(),
                ));
            }
        };
        if seg_rows > 0 {
            let last_off = (seg_rows - 1)
                .checked_mul(row_stride_bytes)
                .and_then(|d| base_offset.checked_add(d))
                .and_then(|o| o.checked_add(row_bytes as u64))
                .ok_or_else(|| LoaderError::InvalidArgument("shard offset overflowed".into()))?;
            if last_off > seg.fp.len {
                return Err(LoaderError::Checkpoint(format!(
                    "slice end {last_off} exceeds file length {}",
                    seg.fp.len
                )));
            }
        }
        let file_idx = match file_map.get(seg.fp.as_ref()) {
            Some(&idx) => idx,
            None => {
                let idx = u32::try_from(opened_files.len())
                    .map_err(|_| LoaderError::InvalidArgument("too many shard files".into()))?;
                opened_files.push(OpenedShardFile::open(seg.fp.as_ref().clone(), direct_io)?);
                file_map.insert(seg.fp.as_ref().clone(), idx);
                idx
            }
        };
        if seg_rows > 0 {
            let end_row = total_rows
                .checked_add(seg_rows)
                .filter(|&r| usize::try_from(r).is_ok())
                .ok_or_else(|| LoaderError::InvalidArgument("row count overflowed".into()))?;
            shard_entries.push(ShardEntry {
                start_row: total_rows,
                end_row,
                file_idx,
                base_offset,
                row_stride_bytes,
            });
            total_rows = end_row;
        }
    }
    if total_rows != slice.shape[0] as u64 {
        return Err(LoaderError::InvalidArgument(format!(
            "segment row sum ({total_rows}) != slice rows ({})",
            slice.shape[0]
        )));
    }
    Ok(ParsedField {
        row_bytes,
        total_rows,
        shards: shard_entries,
    })
}
