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
use crate::safetensors::{FileFingerprint, TensorSlice};

pub(crate) const FIELD_ALIGN: usize = 64;

#[inline]
fn align_up_64(n: usize) -> Option<usize> {
    n.checked_add(FIELD_ALIGN - 1)
        .map(|v| v & !(FIELD_ALIGN - 1))
}

pub(crate) fn compute_packed_field_offsets(
    field_row_bytes: &[usize],
    num_rows: usize,
) -> Result<(Vec<usize>, usize)> {
    let mut offs = Vec::with_capacity(field_row_bytes.len());
    let mut cursor = 0usize;
    for (idx, &row_bytes) in field_row_bytes.iter().enumerate() {
        let f_bytes = num_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        let end = cursor
            .checked_add(f_bytes)
            .ok_or_else(|| LoaderError::InvalidArgument("gather byte size overflowed".into()))?;
        offs.push(cursor);
        cursor = if idx + 1 < field_row_bytes.len() {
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
    Ok((offs, cursor))
}

fn distribute_proportional(weights: &[u128], total: usize) -> Vec<usize> {
    let n = weights.len();
    if n == 0 || total == 0 {
        return vec![0; n];
    }
    if n == 1 {
        return vec![total];
    }
    let max_w = weights.iter().copied().max().unwrap_or(0);
    if max_w == 0 {
        return vec![0; n];
    }
    // Shift every weight so `sum(w >> shift) <= u64::MAX` (no saturation, and `total * w_s`
    // fits in `u128` without overflow even when `total == isize::MAX`).
    let max_bits = 128 - max_w.leading_zeros();
    let count_bits = usize::BITS - n.leading_zeros();
    let shift = (max_bits + count_bits).saturating_sub(64);
    let total_w_s: u128 = weights.iter().map(|&w| w >> shift).sum();
    if total_w_s == 0 {
        return vec![0; n];
    }
    let total_u128 = total as u128;
    let mut alloc: Vec<usize> = weights
        .iter()
        .map(|&w| ((total_u128 * (w >> shift)) / total_w_s) as usize)
        .collect();
    let allocated: usize = alloc.iter().copied().sum();
    let rem = total.saturating_sub(allocated);
    if rem > 0 {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
        for idx in order.into_iter().take(rem) {
            alloc[idx] += 1;
        }
    }
    alloc
}

static NEXT_POOL_UID: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`RowStore`].
#[derive(Debug, Clone, Copy)]
pub struct RowStoreConfig {
    pub direct_io: bool,
    pub cache_bytes: usize,
}

impl Default for RowStoreConfig {
    fn default() -> Self {
        Self {
            direct_io: true,
            cache_bytes: 0,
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
    pub io_ops: u64,
    pub deduped_rows: u64,
    pub closed: bool,
}

/// Pure CPU/NVMe multi-table `dim=0` row-gather engine for `ModelLoader(offload_tables=...)`.
///
/// Shares one deduplicated shard FD map, one `AsyncPageReader` (`io_uring` / Windows IOCP /
/// `IoPool`), and unified per-`row_bytes` `S3FifoRowCache` pools across all tables. Makes zero
/// GPU runtime calls so [`crate::MailboxStager`] drives both eager and CUDA/HIP Graph
/// transfers through a single engine.
pub struct RowStore {
    id: u64,
    num_tables: usize,
    engine: RwLock<Option<Arc<TableGatherEngine>>>,
}

impl RowStore {
    /// Construct a multi-table pool from `tables[table_id][field_id]`.
    pub fn new(tables_spec: Vec<Vec<TensorSlice>>, config: RowStoreConfig) -> Result<Self> {
        if tables_spec.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "RowStore requires non-empty tables".into(),
            ));
        }
        if config.cache_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "cache_bytes exceeds isize::MAX".into(),
            ));
        }

        let mut file_map: HashMap<FileFingerprint, u32> = HashMap::new();
        let mut opened_files: Vec<OpenedShardFile> = Vec::new();
        let mut tables: Vec<TableSpec> = Vec::with_capacity(tables_spec.len());

        for (t_idx, field_slices) in tables_spec.iter().enumerate() {
            if field_slices.is_empty() {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {t_idx} requires non-empty fields"
                )));
            }
            if field_slices.len() > MAX_FIELDS {
                return Err(LoaderError::InvalidArgument(format!(
                    "table {t_idx} supports at most {MAX_FIELDS} fields; got {}",
                    field_slices.len()
                )));
            }
            let mut fields: Vec<FieldSpec> = Vec::with_capacity(field_slices.len());
            let mut field_row_bytes: Vec<usize> = Vec::with_capacity(field_slices.len());
            let mut expected_total_rows: Option<u64> = None;
            let mut record_bytes = 0usize;

            for (f_idx, slice) in field_slices.iter().enumerate() {
                let parsed =
                    parse_field_slice(slice, config.direct_io, &mut file_map, &mut opened_files)?;
                match expected_total_rows {
                    None => expected_total_rows = Some(parsed.total_rows),
                    Some(exp) if exp != parsed.total_rows => {
                        return Err(LoaderError::InvalidArgument(format!(
                            "table {t_idx} field {f_idx} total rows {} != field 0 total rows {exp}",
                            parsed.total_rows
                        )));
                    }
                    Some(_) => {}
                }
                let cache_offset = record_bytes;
                record_bytes = record_bytes
                    .checked_add(parsed.row_bytes)
                    .filter(|&b| b <= isize::MAX as usize)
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
        for (t_idx, table) in tables.iter().enumerate() {
            by_row_bytes.entry(table.row_bytes).or_default().push(t_idx);
        }
        let groups: Vec<(usize, Vec<usize>)> = by_row_bytes.into_iter().collect();
        let group_disk_bytes: Vec<u128> = groups
            .iter()
            .map(|(rb, idxs)| {
                idxs.iter()
                    .map(|&i| (tables[i].total_rows as u128).saturating_mul(*rb as u128))
                    .fold(0u128, u128::saturating_add)
            })
            .collect();
        let group_budgets = distribute_proportional(&group_disk_bytes, config.cache_bytes);

        let mut caches: Vec<Mutex<S3FifoRowCache>> = Vec::new();
        for ((row_bytes, idxs), budget) in groups.into_iter().zip(group_budgets) {
            if budget == 0 {
                continue;
            }
            let mut total_group_rows = 0u64;
            for &t_idx in &idxs {
                let next_total = total_group_rows
                    .checked_add(tables[t_idx].total_rows)
                    .ok_or_else(|| {
                        LoaderError::InvalidArgument("combined table cache rows overflowed".into())
                    })?;
                tables[t_idx].cache_base_row = total_group_rows;
                total_group_rows = next_total;
            }
            let max_rows = usize::try_from(total_group_rows).unwrap_or(usize::MAX);
            let cache = S3FifoRowCache::try_new(row_bytes, budget, max_rows)?;
            if cache.is_enabled() {
                let cache_idx = caches.len();
                caches.push(Mutex::new(cache));
                for &t_idx in &idxs {
                    tables[t_idx].cache_group = Some(cache_idx);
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
            io_ops: AtomicU64::new(0),
            deduped_rows: AtomicU64::new(0),
        });

        Ok(Self {
            id: NEXT_POOL_UID.fetch_add(1, Ordering::Relaxed),
            num_tables,
            engine: RwLock::new(Some(engine)),
        })
    }

    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn table_layout(&self, table_id: usize) -> Result<(u64, Vec<usize>)> {
        let guard = self.engine.read();
        let eng = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        let table = eng.table(table_id)?;
        Ok((table.total_rows, table.field_row_bytes.clone()))
    }

    pub fn validate_i64_indices(&self, table_id: usize, indices: &[i64]) -> Result<Vec<u64>> {
        let guard = self.engine.read();
        let eng = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        eng.table(table_id)?.validate_i64_indices(indices)
    }

    /// Gather pre-validated `u64` `indices` into packed `dst` at `field_dst_offs`.
    ///
    /// Pure CPU / S3-FIFO / `AsyncPageReader` path with zero GPU calls; safe inside Host Nodes.
    pub fn gather_packed(
        &self,
        table_id: usize,
        indices: &[u64],
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<()> {
        let guard = self.engine.read();
        let eng = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        eng.gather_packed(table_id, indices, dst, field_dst_offs)
    }

    /// Validate signed `i64` `indices` and gather into packed `dst` under a single read lock.
    ///
    /// Pure CPU / S3-FIFO / `AsyncPageReader` path with zero GPU calls; safe inside Host Nodes.
    pub fn gather_packed_i64(
        &self,
        table_id: usize,
        indices: &[i64],
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<()> {
        let guard = self.engine.read();
        let eng = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        let validated = eng.table(table_id)?.validate_i64_indices(indices)?;
        eng.gather_packed(table_id, &validated, dst, field_dst_offs)
    }

    /// Clear all cached rows while keeping open shard file descriptors ready for subsequent gathers.
    pub fn clear_idle(&self) -> Result<()> {
        let guard = self.engine.read();
        let eng = guard
            .as_ref()
            .ok_or_else(|| LoaderError::State("RowStore is closed".into()))?;
        eng.clear_caches();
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
            Some(eng) => RowStoreStats {
                num_tables: self.num_tables,
                num_open_files: eng.files.len(),
                cache: eng.aggregate_cache_stats(),
                disk_reads: eng.disk_reads.load(Ordering::Relaxed),
                io_ops: eng.io_ops.load(Ordering::Relaxed),
                deduped_rows: eng.deduped_rows.load(Ordering::Relaxed),
                closed: false,
            },
            None => RowStoreStats {
                num_tables: self.num_tables,
                num_open_files: 0,
                cache: RowCacheStats::default(),
                disk_reads: 0,
                io_ops: 0,
                deduped_rows: 0,
                closed: true,
            },
        }
    }
}
