use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_operations};
use crate::direct_io::validate_disjoint_ranges as validate_disjoint_span_ranges;
use crate::error::{LoaderError, Result};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

const STACK_DEDUPLICATE_LIMIT: usize = 32;
pub(super) const MAX_FIELDS: usize = 64;

fn validate_disjoint_ranges(ranges: &[(usize, usize)]) -> Result<()> {
    if ranges.len() <= 1 {
        return Ok(());
    }
    let mut spans = Vec::with_capacity(ranges.len());
    for &(start, size_bytes) in ranges {
        if size_bytes == 0 {
            continue;
        }
        let end = start
            .checked_add(size_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("destination range overflowed".into()))?;
        spans.push((start, end));
    }
    validate_disjoint_span_ranges(&mut spans, "row_store_gather")
}

#[derive(Debug, Clone)]
pub(super) struct ShardEntry {
    start_row: u64,
    end_row: u64,
    file_index: u32,
    base_offset: u64,
    row_stride_bytes: u64,
}

fn with_deduplicated<R>(
    indices: &[u64],
    callback: impl FnOnce(&[(u64, usize)], &[(usize, usize)]) -> Result<R>,
) -> Result<R> {
    if indices.len() <= 1 {
        let single = indices.first().map(|&row_id| [(row_id, 0usize)]);
        return callback(single.as_ref().map_or(&[], |pair| pair.as_slice()), &[]);
    }
    if indices.len() <= STACK_DEDUPLICATE_LIMIT {
        let mut unique = [(0u64, 0usize); STACK_DEDUPLICATE_LIMIT];
        let mut duplicates = [(0usize, 0usize); STACK_DEDUPLICATE_LIMIT];
        let (mut num_unique, mut num_duplicates) = (0usize, 0usize);
        for (position, &row_id) in indices.iter().enumerate() {
            if let Some(&(_, source_position)) =
                unique[..num_unique].iter().find(|&&(row, _)| row == row_id)
            {
                duplicates[num_duplicates] = (source_position, position);
                num_duplicates += 1;
            } else {
                unique[num_unique] = (row_id, position);
                num_unique += 1;
            }
        }
        return callback(&unique[..num_unique], &duplicates[..num_duplicates]);
    }
    let mut seen: HashMap<u64, usize> = HashMap::new();
    seen.try_reserve(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("deduplicate map allocation failed".into()))?;
    let mut unique: Vec<(u64, usize)> = Vec::new();
    unique
        .try_reserve(indices.len())
        .map_err(|_| LoaderError::InvalidArgument("deduplicate list allocation failed".into()))?;
    let mut duplicates: Vec<(usize, usize)> = Vec::new();
    for (position, &row_id) in indices.iter().enumerate() {
        if let Some(&source_position) = seen.get(&row_id) {
            duplicates.try_reserve(1).map_err(|_| {
                LoaderError::InvalidArgument("deduplicate list allocation failed".into())
            })?;
            duplicates.push((source_position, position));
        } else {
            seen.insert(row_id, position);
            unique.push((row_id, position));
        }
    }
    callback(&unique, &duplicates)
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
            let index = self.shards.partition_point(|entry| entry.end_row <= row_id);
            &self.shards[index]
        };
        let offset = shard.base_offset + (row_id - shard.start_row) * shard.row_stride_bytes;
        (shard.file_index, offset)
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
        for &index in indices {
            if index < 0 || (index as u64) >= self.total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {index} out of bounds for {} rows",
                    self.total_rows
                )));
            }
            out.push(index as u64);
        }
        Ok(out)
    }

    fn validate_u64_indices(&self, indices: &[u64]) -> Result<()> {
        for &index in indices {
            if index >= self.total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {index} out of bounds for {} rows",
                    self.total_rows
                )));
            }
        }
        Ok(())
    }

    fn push_row_misses(
        &self,
        row_id: u64,
        destination_position: usize,
        field_destination_offsets: &[usize],
        misses: &mut Vec<MissTask>,
    ) -> Result<()> {
        misses
            .try_reserve(self.fields.len())
            .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
        for (field_index, field) in self.fields.iter().enumerate() {
            let (file_index, offset) = field.resolve_row(row_id);
            misses.push(MissTask {
                file_index,
                offset,
                size_bytes: field.row_bytes,
                destination_offset: field_destination_offsets[field_index]
                    + destination_position * field.row_bytes,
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
    pub(super) io_operations: AtomicU64,
    pub(super) deduplicated_rows: AtomicU64,
}

impl TableGatherEngine {
    #[inline]
    pub(super) fn get_table(&self, table_id: usize) -> Result<&TableSpec> {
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
        unique_rows: &[(u64, usize)],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<ProbeMisses> {
        let mut rows = Vec::new();
        let mut tasks = Vec::new();
        if let Some(group_index) = table.cache_group {
            let mut cache = self.caches[group_index].lock();
            for &(row_id, destination_position) in unique_rows {
                let key = table.cache_base_row + row_id;
                if let Some(cached) = cache.get_slice(key) {
                    for (field_index, field) in table.fields.iter().enumerate() {
                        let destination_offset = field_destination_offsets[field_index]
                            + destination_position * field.row_bytes;
                        let source_offset = field.cache_offset;
                        destination[destination_offset..destination_offset + field.row_bytes]
                            .copy_from_slice(
                                &cached[source_offset..source_offset + field.row_bytes],
                            );
                    }
                } else {
                    rows.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    rows.push((row_id, destination_position));
                    table.push_row_misses(
                        row_id,
                        destination_position,
                        field_destination_offsets,
                        &mut tasks,
                    )?;
                }
            }
        } else {
            rows.try_reserve_exact(unique_rows.len())
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            let total_misses = unique_rows
                .len()
                .checked_mul(table.fields.len())
                .ok_or_else(|| LoaderError::InvalidArgument("miss count overflowed".into()))?;
            tasks
                .try_reserve_exact(total_misses)
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            for &(row_id, destination_position) in unique_rows {
                rows.push((row_id, destination_position));
                table.push_row_misses(
                    row_id,
                    destination_position,
                    field_destination_offsets,
                    &mut tasks,
                )?;
            }
        }
        Ok(ProbeMisses { rows, tasks })
    }

    pub(super) fn gather_packed(
        &self,
        table_id: usize,
        indices: &[u64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        let table = self.get_table(table_id)?;
        if field_destination_offsets.len() != table.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "field_destination_offsets length {} != expected {}",
                field_destination_offsets.len(),
                table.fields.len()
            )));
        }
        table.validate_u64_indices(indices)?;
        let mut ranges = Vec::with_capacity(table.fields.len());
        for (field_index, field) in table.fields.iter().enumerate() {
            let need = indices.len().checked_mul(field.row_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("gather output size overflowed".into())
            })?;
            let end = field_destination_offsets[field_index]
                .checked_add(need)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("gather destination offset overflowed".into())
                })?;
            if end > destination.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {field_index} destination range [{}..{end}) exceeds buffer length {}",
                    field_destination_offsets[field_index],
                    destination.len()
                )));
            }
            ranges.push((field_destination_offsets[field_index], need));
        }
        validate_disjoint_ranges(&ranges)?;
        if indices.is_empty() {
            return Ok(());
        }

        with_deduplicated(indices, |unique, duplicates| {
            let probed =
                self.probe_cache_into(table, unique, destination, field_destination_offsets)?;
            self.read_misses(
                table,
                &probed.rows,
                probed.tasks,
                destination,
                field_destination_offsets,
            )?;
            if !duplicates.is_empty() {
                for (field_index, field) in table.fields.iter().enumerate() {
                    let base = field_destination_offsets[field_index];
                    let row_bytes = field.row_bytes;
                    for &(source_position, destination_position) in duplicates {
                        let source_offset = base + source_position * row_bytes;
                        destination.copy_within(
                            source_offset..source_offset + row_bytes,
                            base + destination_position * row_bytes,
                        );
                    }
                }
                self.deduplicated_rows
                    .fetch_add(duplicates.len() as u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn read_misses(
        &self,
        table: &TableSpec,
        missed_rows: &[(u64, usize)],
        mut misses: Vec<MissTask>,
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if misses.len() > 1 {
            misses.sort_unstable_by_key(|miss| (miss.file_index, miss.offset));
        }

        let operations = plan_read_operations(&misses)?;
        self.async_reader
            .read_operations(&self.files, &operations, &misses, destination)?;

        self.disk_reads
            .fetch_add(missed_rows.len() as u64, Ordering::Relaxed);
        self.io_operations
            .fetch_add(operations.len() as u64, Ordering::Relaxed);

        if let Some(group_index) = table.cache_group {
            let mut cache = self.caches[group_index].lock();
            for &(row_id, destination_position) in missed_rows {
                let key = table.cache_base_row + row_id;
                cache.insert_with(key, |slot_buffer| {
                    for (field_index, field) in table.fields.iter().enumerate() {
                        let source_offset = field_destination_offsets[field_index]
                            + destination_position * field.row_bytes;
                        let destination_offset = field.cache_offset;
                        slot_buffer[destination_offset..destination_offset + field.row_bytes]
                            .copy_from_slice(
                                &destination[source_offset..source_offset + field.row_bytes],
                            );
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

    pub(super) fn collect_cache_stats(&self) -> RowCacheStats {
        let mut total = RowCacheStats::default();
        for cache in &self.caches {
            let stats = cache.lock().stats();
            total.max_cached_rows += stats.max_cached_rows;
            total.num_cached_rows += stats.num_cached_rows;
            total.hits += stats.hits;
            total.misses += stats.misses;
            total.evictions += stats.evictions;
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
        .try_fold(slice.dtype.element_bytes(), |accumulator, &dim| {
            accumulator.checked_mul(dim)
        })
        .filter(|&bytes| bytes > 0 && bytes <= isize::MAX as usize)
        .ok_or_else(|| LoaderError::InvalidArgument("invalid or overflowing row shape".into()))?;

    let mut shard_entries: Vec<ShardEntry> = Vec::with_capacity(slice.segments.len());
    let mut total_rows = 0u64;
    for segment in slice.segments.iter() {
        if !segment.nbytes.is_multiple_of(row_bytes as u64) {
            return Err(LoaderError::InvalidArgument(
                "slice segments must align to whole dim-0 rows".into(),
            ));
        }
        let segment_rows = segment.nbytes / (row_bytes as u64);
        let (base_offset, row_stride_bytes) = match &segment.layout {
            SliceLayout::Contiguous { offset } => (*offset, row_bytes as u64),
            SliceLayout::Strided2D {
                offset,
                chunk_bytes,
                stride_bytes,
                num_chunks,
            } if *chunk_bytes == row_bytes && *num_chunks as u64 == segment_rows => {
                (*offset, *stride_bytes)
            }
            _ => {
                return Err(LoaderError::InvalidArgument(
                    "slice must be row-contiguous (contiguous or dim-1 strided 2-D)".into(),
                ));
            }
        };
        if segment_rows > 0 {
            let last_offset = (segment_rows - 1)
                .checked_mul(row_stride_bytes)
                .and_then(|delta| base_offset.checked_add(delta))
                .and_then(|offset| offset.checked_add(row_bytes as u64))
                .ok_or_else(|| LoaderError::InvalidArgument("shard offset overflowed".into()))?;
            if last_offset > segment.fingerprint.size_bytes {
                return Err(LoaderError::Checkpoint(format!(
                    "slice end {last_offset} exceeds file length {}",
                    segment.fingerprint.size_bytes
                )));
            }
        }
        let file_index = match file_map.get(segment.fingerprint.as_ref()) {
            Some(&index) => index,
            None => {
                let index = u32::try_from(opened_files.len())
                    .map_err(|_| LoaderError::InvalidArgument("too many shard files".into()))?;
                opened_files.push(OpenedShardFile::open(
                    segment.fingerprint.as_ref().clone(),
                    direct_io,
                )?);
                file_map.insert(segment.fingerprint.as_ref().clone(), index);
                index
            }
        };
        if segment_rows > 0 {
            let end_row = total_rows
                .checked_add(segment_rows)
                .filter(|&rows| usize::try_from(rows).is_ok())
                .ok_or_else(|| LoaderError::InvalidArgument("row count overflowed".into()))?;
            shard_entries.push(ShardEntry {
                start_row: total_rows,
                end_row,
                file_index,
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
