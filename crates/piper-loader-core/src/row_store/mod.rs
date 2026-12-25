mod engine;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};

use self::engine::{FieldSpec, MAX_FIELDS, TableGatherEngine, TableSpec, parse_field_slice};
use crate::async_page_io::{AsyncPageReader, OpenedShardFile};
use crate::error::{LoaderError, Result};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{FileFingerprint, FileTensor};

pub(crate) const FIELD_ALIGNMENT: usize = 64;

#[inline]
fn align_up_64(value: usize) -> Option<usize> {
    value
        .checked_add(FIELD_ALIGNMENT - 1)
        .map(|rounded| rounded & !(FIELD_ALIGNMENT - 1))
}

pub(crate) fn compute_packed_field_offsets_into(
    field_row_bytes: &[usize],
    num_rows: usize,
    offsets: &mut Vec<usize>,
) -> Result<usize> {
    offsets.clear();
    offsets
        .try_reserve(field_row_bytes.len())
        .map_err(|_| LoaderError::InvalidArgument("gather offset allocation failed".into()))?;
    let mut cursor = 0usize;
    for (index, &row_bytes) in field_row_bytes.iter().enumerate() {
        let field_bytes = num_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        let end = cursor
            .checked_add(field_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        offsets.push(cursor);
        cursor = if index + 1 < field_row_bytes.len() {
            align_up_64(end)
                .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?
        } else {
            end
        };
    }
    if cursor > isize::MAX as usize {
        return Err(LoaderError::InvalidArgument(
            "gather byte size exceeds isize::MAX".into(),
        ));
    }
    Ok(cursor)
}

fn distribute_proportional(weights: &[u128], total: usize) -> Vec<usize> {
    let num_weights = weights.len();
    if num_weights == 0 || total == 0 {
        return vec![0; num_weights];
    }
    if num_weights == 1 {
        return vec![total];
    }
    let max_weight = weights.iter().copied().max().unwrap_or(0);
    if max_weight == 0 {
        return vec![0; num_weights];
    }
    // Shift every weight so `sum(weight >> shift) <= u64::MAX` (no saturation, and `total * shifted`
    // fits in `u128` without overflow even when `total == isize::MAX`).
    let max_bits = 128 - max_weight.leading_zeros();
    let count_bits = usize::BITS - num_weights.leading_zeros();
    let shift = (max_bits + count_bits).saturating_sub(64);
    let total_shifted_weight: u128 = weights.iter().map(|&weight| weight >> shift).sum();
    if total_shifted_weight == 0 {
        return vec![0; num_weights];
    }
    let total_u128 = total as u128;
    let mut budgets: Vec<usize> = weights
        .iter()
        .map(|&weight| ((total_u128 * (weight >> shift)) / total_shifted_weight) as usize)
        .collect();
    let allocated: usize = budgets.iter().copied().sum();
    let remaining = total.saturating_sub(allocated);
    if remaining > 0 {
        let mut order: Vec<usize> = (0..num_weights).collect();
        order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
        for index in order.into_iter().take(remaining) {
            budgets[index] += 1;
        }
    }
    budgets
}

/// Configuration for [`RowStore`].
#[derive(Debug, Clone, Copy)]
pub struct RowStoreConfig {
    pub direct_io: bool,
    pub max_cache_bytes: usize,
}

impl Default for RowStoreConfig {
    fn default() -> Self {
        Self {
            direct_io: true,
            max_cache_bytes: 0,
        }
    }
}

/// Observable aggregate runtime counters for [`RowStore`].
#[derive(Debug, Clone, Copy, Default)]
pub struct RowStoreStats {
    pub num_tables: usize,
    pub num_open_files: usize,
    pub cache: RowCacheStats,
    pub disk_reads: u64,
    pub io_operations: u64,
    pub deduplicated_rows: u64,
    pub is_closed: bool,
}

/// Pure CPU/NVMe multi-table `dim=0` row-gather engine for `ModelLoader(offload_tables=...)`.
///
/// Shares one deduplicated shard FD map, one `AsyncPageReader` (`io_uring` / Windows IOCP /
/// `IoPool`), and unified per-`row_bytes` `S3FifoRowCache` stores across all tables. Makes zero
/// GPU runtime calls so [`crate::MailboxStager`] drives both eager and CUDA/HIP Graph
/// transfers through a single engine.
pub struct RowStore {
    num_tables: usize,
    engine: RwLock<Option<Arc<TableGatherEngine>>>,
}

impl RowStore {
    /// Construct a multi-table row store from `tables[table_id][field_id]`.
    pub fn new(tables_spec: Vec<Vec<FileTensor>>, config: RowStoreConfig) -> Result<Self> {
        if tables_spec.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "RowStore requires non-empty tables".into(),
            ));
        }
        if config.max_cache_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "max_cache_bytes exceeds isize::MAX".into(),
            ));
        }

        let mut file_map: HashMap<FileFingerprint, u32> = HashMap::new();
        let mut opened_files: Vec<OpenedShardFile> = Vec::new();
        let mut tables: Vec<TableSpec> = Vec::with_capacity(tables_spec.len());

        for (table_index, field_slices) in tables_spec.iter().enumerate() {
            if field_slices.is_empty() {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {table_index} requires non-empty fields"
                )));
            }
            if field_slices.len() > MAX_FIELDS {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {table_index} supports at most {MAX_FIELDS} fields; got {}",
                    field_slices.len()
                )));
            }
            let mut fields: Vec<FieldSpec> = Vec::with_capacity(field_slices.len());
            let mut field_row_bytes: Vec<usize> = Vec::with_capacity(field_slices.len());
            let mut expected_total_rows: Option<u64> = None;
            let mut record_bytes = 0usize;

            for (field_index, slice) in field_slices.iter().enumerate() {
                let parsed =
                    parse_field_slice(slice, config.direct_io, &mut file_map, &mut opened_files)?;
                match expected_total_rows {
                    None => expected_total_rows = Some(parsed.total_rows),
                    Some(expected) if expected != parsed.total_rows => {
                        return Err(LoaderError::InvalidArgument(format!(
                            "table {table_index} field {field_index} total rows {} != field 0 total rows {expected}",
                            parsed.total_rows
                        )));
                    }
                    Some(_) => {}
                }
                let cache_offset = record_bytes;
                record_bytes = record_bytes
                    .checked_add(parsed.row_bytes)
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("combined field row bytes overflowed".into())
                    })?;
                field_row_bytes.push(parsed.row_bytes);
                fields.push(FieldSpec {
                    row_bytes: parsed.row_bytes,
                    cache_offset,
                    shards: parsed.shards,
                });
            }

            tables.push(TableSpec {
                fields,
                field_row_bytes,
                row_bytes: record_bytes,
                total_rows: expected_total_rows.unwrap_or(0),
                cache_group: None,
                cache_base_row: 0,
            });
        }

        // Group tables with identical `row_bytes` into shared S3-FIFO caches with collision-free
        // contiguous `cache_base_row` key spaces and proportional disk-byte budget splits.
        let mut by_row_bytes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (table_index, table) in tables.iter().enumerate() {
            by_row_bytes
                .entry(table.row_bytes)
                .or_default()
                .push(table_index);
        }
        let groups: Vec<(usize, Vec<usize>)> = by_row_bytes.into_iter().collect();
        let group_disk_bytes: Vec<u128> = groups
            .iter()
            .map(|(row_bytes, table_indices)| {
                table_indices
                    .iter()
                    .map(|&index| {
                        (tables[index].total_rows as u128).saturating_mul(*row_bytes as u128)
                    })
                    .fold(0u128, u128::saturating_add)
            })
            .collect();
        let group_budgets = distribute_proportional(&group_disk_bytes, config.max_cache_bytes);

        let mut caches: Vec<Mutex<S3FifoRowCache>> = Vec::new();
        for ((row_bytes, table_indices), budget) in groups.into_iter().zip(group_budgets) {
            if budget == 0 {
                continue;
            }
            let mut total_group_rows = 0u64;
            for &table_index in &table_indices {
                let next_total = total_group_rows
                    .checked_add(tables[table_index].total_rows)
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("combined table cache rows overflowed".into())
                    })?;
                tables[table_index].cache_base_row = total_group_rows;
                total_group_rows = next_total;
            }
            let max_rows = usize::try_from(total_group_rows).unwrap_or(usize::MAX);
            let cache = S3FifoRowCache::try_new(row_bytes, budget, max_rows)?;
            if cache.is_enabled() {
                let cache_index = caches.len();
                caches.push(Mutex::new(cache));
                for &table_index in &table_indices {
                    tables[table_index].cache_group = Some(cache_index);
                }
            }
        }

        let num_tables = tables.len();
        let files: Arc<[OpenedShardFile]> = Arc::from(opened_files);
        let async_reader = AsyncPageReader::new(&files);
        let engine = Arc::new(TableGatherEngine {
            tables,
            async_reader,
            files,
            caches,
            disk_reads: AtomicU64::new(0),
            io_operations: AtomicU64::new(0),
            deduplicated_rows: AtomicU64::new(0),
        });

        Ok(Self {
            num_tables,
            engine: RwLock::new(Some(engine)),
        })
    }

    pub(crate) fn get_table_layout(&self, table_id: usize) -> Result<(u64, Vec<usize>)> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        let table = engine.get_table(table_id)?;
        Ok((table.total_rows, table.field_row_bytes.clone()))
    }

    /// Gather pre-validated `u64` `indices` into packed `destination` at
    /// `field_destination_offsets`.
    ///
    /// Pure CPU / S3-FIFO / `AsyncPageReader` path with zero GPU calls; safe in `MailboxStager`
    /// workers.
    pub fn gather_packed(
        &self,
        table_id: usize,
        indices: &[u64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        self.gather_tables_packed(&[table_id], indices, destination, field_destination_offsets)
    }

    /// Validate signed `i64` `indices` and gather into packed `destination` under a single read
    /// lock.
    ///
    /// Pure CPU / S3-FIFO / `AsyncPageReader` path with zero GPU calls; safe in `MailboxStager`
    /// workers.
    pub fn gather_packed_i64(
        &self,
        table_id: usize,
        indices: &[i64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        self.gather_tables_packed_i64(&[table_id], indices, destination, field_destination_offsets)
    }

    /// Validate unsigned `u64` `indices` and gather identical row IDs across `table_ids` in a
    /// single deduplicated `AsyncPageReader` batch, packing `table_ids.len() * indices.len()`
    /// rows per field in table-major order at `field_destination_offsets`.
    pub(crate) fn gather_tables_packed(
        &self,
        table_ids: &[usize],
        indices: &[u64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        engine.with_resolved_tables(table_ids, |tables, min_total_rows| {
            TableSpec::validate_u64_indices(min_total_rows, indices)?;
            engine.gather_resolved_tables_packed(
                tables,
                indices,
                destination,
                field_destination_offsets,
            )
        })
    }

    /// Validate signed `i64` `indices` and gather identical row IDs across `table_ids` in a single
    /// deduplicated `AsyncPageReader` batch, packing `table_ids.len() * indices.len()` rows per
    /// field in table-major order at `field_destination_offsets`.
    pub fn gather_tables_packed_i64(
        &self,
        table_ids: &[usize],
        indices: &[i64],
        destination: &mut [u8],
        field_destination_offsets: &[usize],
    ) -> Result<()> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        engine.with_resolved_tables(table_ids, |tables, min_total_rows| {
            let validated = TableSpec::validate_i64_indices(min_total_rows, indices)?;
            engine.gather_resolved_tables_packed(
                tables,
                &validated,
                destination,
                field_destination_offsets,
            )
        })
    }

    /// Clear all cached rows while keeping open shard file descriptors ready for subsequent gathers.
    pub fn clear_idle(&self) -> Result<()> {
        let guard = self.engine.read();
        let engine = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        engine.clear_caches();
        Ok(())
    }

    /// Close all open shard file descriptors and free row-cache storage (idempotent).
    pub fn close(&self) {
        let taken = self.engine.write().take();
        drop(taken);
    }

    #[must_use]
    pub fn stats(&self) -> RowStoreStats {
        let guard = self.engine.read();
        match guard.as_ref() {
            Some(engine) => RowStoreStats {
                num_tables: self.num_tables,
                num_open_files: engine.files.len(),
                cache: engine.collect_cache_stats(),
                disk_reads: engine.disk_reads.load(Ordering::Relaxed),
                io_operations: engine.io_operations.load(Ordering::Relaxed),
                deduplicated_rows: engine.deduplicated_rows.load(Ordering::Relaxed),
                is_closed: false,
            },
            None => RowStoreStats {
                num_tables: self.num_tables,
                num_open_files: 0,
                cache: RowCacheStats::default(),
                disk_reads: 0,
                io_operations: 0,
                deduplicated_rows: 0,
                is_closed: true,
            },
        }
    }
}
