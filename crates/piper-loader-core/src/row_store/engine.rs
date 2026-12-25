use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_operations};
use crate::direct_io::validate_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

const STACK_DEDUPLICATE_LIMIT: usize = 128;
const STACK_DEDUPLICATE_SLOTS: usize = 256;
const STACK_DEDUPLICATE_SHIFT: u32 = u64::BITS - STACK_DEDUPLICATE_SLOTS.trailing_zeros();
const STACK_TABLE_BATCH_LIMIT: usize = 32;
pub(super) const MAX_FIELDS: usize = 64;

const _: () = assert!(
    STACK_DEDUPLICATE_LIMIT < u8::MAX as usize
        && STACK_DEDUPLICATE_SLOTS.is_power_of_two()
        && STACK_DEDUPLICATE_SLOTS >= STACK_DEDUPLICATE_LIMIT * 2
);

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
        let mut slots = [u8::MAX; STACK_DEDUPLICATE_SLOTS];
        let mut unique = [(0u64, 0usize); STACK_DEDUPLICATE_LIMIT];
        let mut duplicates = [(0usize, 0usize); STACK_DEDUPLICATE_LIMIT];
        let (mut num_unique, mut num_duplicates) = (0usize, 0usize);
        for (position, &row_id) in indices.iter().enumerate() {
            let mut slot =
                (row_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> STACK_DEDUPLICATE_SHIFT) as usize;
            loop {
                let entry = slots[slot];
                if entry == u8::MAX {
                    slots[slot] = num_unique as u8;
                    unique[num_unique] = (row_id, position);
                    num_unique += 1;
                    break;
                }
                let unique_index = entry as usize;
                if unique[unique_index].0 == row_id {
                    duplicates[num_duplicates] = (unique[unique_index].1, position);
                    num_duplicates += 1;
                    break;
                }
                slot = (slot + 1) & (STACK_DEDUPLICATE_SLOTS - 1);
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
    pub(super) fn validate_i64_indices(total_rows: u64, indices: &[i64]) -> Result<Vec<u64>> {
        let mut out = Vec::new();
        out.try_reserve_exact(indices.len())
            .map_err(|_| LoaderError::InvalidArgument("index copy allocation failed".into()))?;
        for &index in indices {
            if index < 0 || (index as u64) >= total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {index} out of bounds for {total_rows} rows"
                )));
            }
            out.push(index as u64);
        }
        Ok(out)
    }

    pub(super) fn validate_u64_indices(total_rows: u64, indices: &[u64]) -> Result<()> {
        for &index in indices {
            if index >= total_rows {
                return Err(LoaderError::InvalidArgument(format!(
                    "row index {index} out of bounds for {total_rows} rows"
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

struct MissedRow {
    table_position: usize,
    row_id: u64,
    destination_position: usize,
}

struct ProbeMisses {
    num_missed_rows: usize,
    cached_rows: Vec<MissedRow>,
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

    pub(super) fn with_resolved_tables<R>(
        &self,
        table_ids: &[usize],
        callback: impl FnOnce(&[&TableSpec], u64) -> Result<R>,
    ) -> Result<R> {
        let (&first_id, rest) = table_ids
            .split_first()
            .ok_or_else(|| LoaderError::InvalidArgument("table_ids must be non-empty".into()))?;
        let first = self.get_table(first_id)?;
        let mut min_total_rows = first.total_rows;
        let mut resolve_next = |table_id: usize| -> Result<&TableSpec> {
            let table = self.get_table(table_id)?;
            if table.field_row_bytes != first.field_row_bytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {table_id} field_row_bytes {:?} != table {first_id} field_row_bytes {:?}",
                    table.field_row_bytes, first.field_row_bytes
                )));
            }
            min_total_rows = min_total_rows.min(table.total_rows);
            Ok(table)
        };
        if table_ids.len() <= STACK_TABLE_BATCH_LIMIT {
            let mut stack = [first; STACK_TABLE_BATCH_LIMIT];
            for (slot, &table_id) in stack[1..].iter_mut().zip(rest) {
                *slot = resolve_next(table_id)?;
            }
            return callback(&stack[..table_ids.len()], min_total_rows);
        }
        let mut tables = Vec::new();
        tables
            .try_reserve_exact(table_ids.len())
            .map_err(|_| LoaderError::InvalidArgument("table batch allocation failed".into()))?;
        tables.push(first);
        for &table_id in rest {
            tables.push(resolve_next(table_id)?);
        }
        callback(&tables, min_total_rows)
    }

    fn probe_tables_cache_into(
        &self,
        tables: &[&TableSpec],
        num_indices: usize,
        unique_rows: &[(u64, usize)],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<ProbeMisses> {
        let num_fields = tables[0].fields.len();
        let cache_group = tables[0].cache_group;
        debug_assert!(tables.iter().all(|table| table.cache_group == cache_group));
        let mut table_offsets = [0usize; MAX_FIELDS];
        let mut tasks = Vec::new();

        let Some(group_index) = cache_group else {
            let num_missed_rows = tables
                .len()
                .checked_mul(unique_rows.len())
                .ok_or_else(|| LoaderError::InvalidArgument("miss count overflowed".into()))?;
            let total_misses = num_missed_rows
                .checked_mul(num_fields)
                .ok_or_else(|| LoaderError::InvalidArgument("miss count overflowed".into()))?;
            tasks
                .try_reserve(total_misses)
                .map_err(|_| LoaderError::InvalidArgument("miss list allocation failed".into()))?;
            for (table_position, &table) in tables.iter().enumerate() {
                for field_index in 0..num_fields {
                    table_offsets[field_index] = field_destination_offsets[field_index]
                        + table_position * num_indices * table.fields[field_index].row_bytes;
                }
                let offsets = &table_offsets[..num_fields];
                for &(row_id, destination_position) in unique_rows {
                    table.push_row_misses(row_id, destination_position, offsets, &mut tasks)?;
                }
            }
            return Ok(ProbeMisses {
                num_missed_rows,
                cached_rows: Vec::new(),
                tasks,
            });
        };

        let mut cached_rows = Vec::new();
        let mut cache = self.caches[group_index].lock();
        for (table_position, &table) in tables.iter().enumerate() {
            for field_index in 0..num_fields {
                table_offsets[field_index] = field_destination_offsets[field_index]
                    + table_position * num_indices * table.fields[field_index].row_bytes;
            }
            let offsets = &table_offsets[..num_fields];
            for &(row_id, destination_position) in unique_rows {
                let key = table.cache_base_row + row_id;
                if let Some(cached) = cache.get_slice(key) {
                    for (field_index, field) in table.fields.iter().enumerate() {
                        let destination_offset =
                            offsets[field_index] + destination_position * field.row_bytes;
                        let source_offset = field.cache_offset;
                        destination[destination_offset..destination_offset + field.row_bytes]
                            .copy_from_slice(
                                &cached[source_offset..source_offset + field.row_bytes],
                            );
                    }
                } else {
                    cached_rows.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    cached_rows.push(MissedRow {
                        table_position,
                        row_id,
                        destination_position,
                    });
                    table.push_row_misses(row_id, destination_position, offsets, &mut tasks)?;
                }
            }
        }
        Ok(ProbeMisses {
            num_missed_rows: cached_rows.len(),
            cached_rows,
            tasks,
        })
    }

    pub(super) fn gather_resolved_tables_packed(
        &self,
        tables: &[&TableSpec],
        indices: &[u64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        let first = tables[0];
        if field_destination_offsets.len() != first.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "field_destination_offsets length {} != expected {}",
                field_destination_offsets.len(),
                first.fields.len()
            )));
        }

        let total_rows_out = tables
            .len()
            .checked_mul(indices.len())
            .ok_or_else(|| LoaderError::InvalidArgument("gather output size overflowed".into()))?;
        let mut spans = [(0usize, 0usize); MAX_FIELDS];
        let mut num_spans = 0usize;
        for (field_index, field) in first.fields.iter().enumerate() {
            let need = total_rows_out.checked_mul(field.row_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("gather output size overflowed".into())
            })?;
            let start = field_destination_offsets[field_index];
            let end = start.checked_add(need).ok_or_else(|| {
                LoaderError::InvalidArgument("gather destination offset overflowed".into())
            })?;
            if end > destination.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {field_index} destination range [{start}..{end}) exceeds buffer length {}",
                    destination.len()
                )));
            }
            if need > 0 {
                spans[num_spans] = (start, end);
                num_spans += 1;
            }
        }
        validate_disjoint_ranges(&mut spans[..num_spans], "row_store_gather")?;
        if indices.is_empty() {
            return Ok(());
        }

        with_deduplicated(indices, |unique, duplicates| {
            let probed = self.probe_tables_cache_into(
                tables,
                indices.len(),
                unique,
                destination,
                field_destination_offsets,
            )?;
            self.read_table_misses(
                tables,
                indices.len(),
                probed,
                destination,
                field_destination_offsets,
            )?;
            if !duplicates.is_empty() {
                for (field_index, field) in first.fields.iter().enumerate() {
                    let row_bytes = field.row_bytes;
                    let table_stride = indices.len() * row_bytes;
                    for table_position in 0..tables.len() {
                        let base =
                            field_destination_offsets[field_index] + table_position * table_stride;
                        for &(source_position, destination_position) in duplicates {
                            let source_offset = base + source_position * row_bytes;
                            destination.copy_within(
                                source_offset..source_offset + row_bytes,
                                base + destination_position * row_bytes,
                            );
                        }
                    }
                }
                self.deduplicated_rows
                    .fetch_add((duplicates.len() * tables.len()) as u64, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn read_table_misses(
        &self,
        tables: &[&TableSpec],
        num_indices: usize,
        probed: ProbeMisses,
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        let mut misses = probed.tasks;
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
            .fetch_add(probed.num_missed_rows as u64, Ordering::Relaxed);
        self.io_operations
            .fetch_add(operations.len() as u64, Ordering::Relaxed);

        if let Some(group_index) = tables[0].cache_group {
            debug_assert!(
                tables
                    .iter()
                    .all(|table| table.cache_group == Some(group_index))
            );
            let mut cache = self.caches[group_index].lock();
            for missed in &probed.cached_rows {
                let table = tables[missed.table_position];
                let key = table.cache_base_row + missed.row_id;
                cache.insert_with(key, |slot_buffer| {
                    for (field_index, field) in table.fields.iter().enumerate() {
                        let source_offset = field_destination_offsets[field_index]
                            + (missed.table_position * num_indices + missed.destination_position)
                                * field.row_bytes;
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
