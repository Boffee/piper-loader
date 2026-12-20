use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::{Mutex, RwLock};

use crate::async_page_io::{AsyncPageReader, MissTask, OpenedShardFile, plan_read_ops};
use crate::direct_io::check_disjoint_ranges;
use crate::error::{LoaderError, Result};
use crate::row_cache::{RowCacheStats, S3FifoRowCache};
use crate::safetensors::{FileFingerprint, SliceLayout, TensorSlice};

const STACK_DEDUP_LIMIT: usize = 32;
pub(crate) const FIELD_ALIGN: usize = 64;
const MAX_FIELDS: usize = 64;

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

#[derive(Debug, Clone)]
struct ShardEntry {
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

// --- Core Multi-Table GatherEngine -----------------------------------------

struct FieldSpec {
    row_bytes: usize,
    cache_offset: usize,
    shards: Vec<ShardEntry>,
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

struct TableSpec {
    fields: Vec<FieldSpec>,
    field_row_bytes: Vec<usize>,
    row_bytes: usize,
    total_rows: u64,
    cache_group: Option<usize>,
    cache_base_row: u64,
}

impl TableSpec {
    fn validate_i64_indices(&self, indices: &[i64]) -> Result<Vec<u64>> {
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
        field_dst_offs: &[usize],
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
                dst_offset: field_dst_offs[f] + dst_pos * field.row_bytes,
            });
        }
        Ok(())
    }
}

struct ProbeMisses {
    rows: Vec<(u64, usize)>,
    tasks: Vec<MissTask>,
}

struct TableGatherEngine {
    tables: Vec<TableSpec>,
    // Field order matters: `async_reader` drops BEFORE `files` so any io_uring registered FDs
    // unregister while `OpenedShardFile` descriptors are still open.
    async_reader: AsyncPageReader,
    files: Arc<[OpenedShardFile]>,
    caches: Vec<Mutex<S3FifoRowCache>>,
    disk_reads: AtomicU64,
    io_ops: AtomicU64,
    deduped_rows: AtomicU64,
}

impl TableGatherEngine {
    #[inline]
    fn table(&self, table_id: usize) -> Result<&TableSpec> {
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
        field_dst_offs: &[usize],
    ) -> Result<ProbeMisses> {
        let mut rows = Vec::new();
        let mut tasks = Vec::new();
        if let Some(group_idx) = table.cache_group {
            let mut cache = self.caches[group_idx].lock();
            for &(row_id, dst_pos) in items {
                let key = table.cache_base_row + row_id;
                if let Some(cached) = cache.get_slice(key) {
                    for (f, field) in table.fields.iter().enumerate() {
                        let dst_off = field_dst_offs[f] + dst_pos * field.row_bytes;
                        let src_off = field.cache_offset;
                        dst[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&cached[src_off..src_off + field.row_bytes]);
                    }
                } else {
                    rows.try_reserve(1).map_err(|_| {
                        LoaderError::InvalidArgument("miss list allocation failed".into())
                    })?;
                    rows.push((row_id, dst_pos));
                    table.push_row_misses(row_id, dst_pos, field_dst_offs, &mut tasks)?;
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
                table.push_row_misses(row_id, dst_pos, field_dst_offs, &mut tasks)?;
            }
        }
        Ok(ProbeMisses { rows, tasks })
    }

    fn gather_packed(
        &self,
        table_id: usize,
        indices: &[u64],
        dst: &mut [u8],
        field_dst_offs: &[usize],
    ) -> Result<()> {
        let table = self.table(table_id)?;
        if field_dst_offs.len() != table.fields.len() {
            return Err(LoaderError::InvalidArgument(format!(
                "field_dst_offs length {} != expected {}",
                field_dst_offs.len(),
                table.fields.len()
            )));
        }
        table.validate_u64_indices(indices)?;
        let mut ranges = Vec::with_capacity(table.fields.len());
        for (f, field) in table.fields.iter().enumerate() {
            let need = indices.len().checked_mul(field.row_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("gather output size overflowed".into())
            })?;
            let end = field_dst_offs[f].checked_add(need).ok_or_else(|| {
                LoaderError::InvalidArgument("gather destination offset overflowed".into())
            })?;
            if end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "field {f} destination range [{}..{end}) exceeds buffer length {}",
                    field_dst_offs[f],
                    dst.len()
                )));
            }
            ranges.push((field_dst_offs[f], need));
        }
        validate_disjoint_ranges(&ranges)?;
        if indices.is_empty() {
            return Ok(());
        }

        with_deduped(indices, |unique, dups| {
            let probed = self.probe_cache_into(table, unique, dst, field_dst_offs)?;
            self.read_misses(table, &probed.rows, probed.tasks, dst, field_dst_offs)?;
            if !dups.is_empty() {
                for (f, field) in table.fields.iter().enumerate() {
                    let base = field_dst_offs[f];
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
        field_dst_offs: &[usize],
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
                        let src_off = field_dst_offs[f] + dst_pos * field.row_bytes;
                        let dst_off = field.cache_offset;
                        slot_buf[dst_off..dst_off + field.row_bytes]
                            .copy_from_slice(&dst[src_off..src_off + field.row_bytes]);
                    }
                });
            }
        }
        Ok(())
    }

    fn clear_caches(&self) {
        for cache in &self.caches {
            cache.lock().clear();
        }
    }

    fn aggregate_cache_stats(&self) -> RowCacheStats {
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

// --- Public Multi-Table RowStore -------------------------------------------

struct ParsedField {
    row_bytes: usize,
    total_rows: u64,
    shards: Vec<ShardEntry>,
}

fn parse_field_slice(
    slice: &TensorSlice,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafetensorsIndex;
    use std::path::Path;

    fn write_multi_field_st(path: &Path, tensors: &[(&str, &[usize], &[u8])]) {
        let mut entries = Vec::new();
        let mut offset = 0usize;
        for (name, shape, data) in tensors {
            let end = offset + data.len();
            let shape_s = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{shape_s}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut bytes = Vec::with_capacity(8 + header.len() + offset);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for (_, _, data) in tensors {
            bytes.extend_from_slice(data);
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn shared_multi_table_fd_dedup_unified_cache_and_sharded_cat() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("tables.safetensors");
        let rb = 128usize;
        let t0: Vec<u8> = (0..16 * rb).map(|i| (i & 0xFF) as u8).collect();
        let t1: Vec<u8> = (0..16 * rb).map(|i| ((i * 3 + 17) & 0xFF) as u8).collect();
        let t2: Vec<u8> = (0..8 * 64).map(|i| ((i * 7 + 5) & 0xFF) as u8).collect();
        write_multi_field_st(
            &p,
            &[
                ("t0", &[16, rb], &t0),
                ("t1", &[16, rb], &t1),
                ("t2", &[8, 64], &t2),
            ],
        );
        let idx = SafetensorsIndex::open(&p, false).unwrap();

        let pool = RowStore::new(
            vec![
                vec![idx.get("t0").unwrap().clone()],
                vec![idx.get("t1").unwrap().clone()],
                vec![idx.get("t2").unwrap().clone()],
            ],
            RowStoreConfig {
                direct_io: true,
                cache_bytes: 16 * 1024,
            },
        )
        .unwrap();

        // Single shared FD across all 3 tables.
        assert_eq!(pool.stats().num_tables, 3);
        assert_eq!(pool.stats().num_open_files, 1);

        // Table 0 & 1 share one cache without key collisions; Table 2 uses its own row_bytes group.
        let mut out0 = vec![0u8; 3 * rb];
        let mut out1 = vec![0u8; 3 * rb];
        let mut out2 = vec![0u8; 2 * 64];
        pool.gather_packed_i64(0, &[0, 5, 5], &mut out0, &[0])
            .unwrap();
        pool.gather_packed_i64(1, &[0, 5, 15], &mut out1, &[0])
            .unwrap();
        pool.gather_packed_i64(2, &[1, 7], &mut out2, &[0]).unwrap();
        assert_eq!(&out0[..rb], &t0[..rb]);
        assert_eq!(&out0[rb..2 * rb], &t0[5 * rb..6 * rb]);
        assert_eq!(&out0[2 * rb..3 * rb], &t0[5 * rb..6 * rb]);
        assert_eq!(&out1[..rb], &t1[..rb]);
        assert_eq!(&out1[2 * rb..3 * rb], &t1[15 * rb..16 * rb]);
        assert_eq!(&out2[..64], &t2[64..128]);
        assert_eq!(&out2[64..128], &t2[7 * 64..8 * 64]);

        let st1 = pool.stats();
        assert_eq!(st1.deduped_rows, 1);
        assert_eq!(st1.disk_reads, 7);

        // Repeat reads hit unified caches with 0 new disk reads.
        pool.gather_packed_i64(0, &[0, 5], &mut out0[..2 * rb], &[0])
            .unwrap();
        pool.gather_packed_i64(1, &[0, 5], &mut out1[..2 * rb], &[0])
            .unwrap();
        let st2 = pool.stats();
        assert_eq!(st2.disk_reads, st1.disk_reads);
        assert_eq!(st2.cache.hits, 4);

        // clear_idle clears cache rows without closing FDs.
        pool.clear_idle().unwrap();
        assert_eq!(pool.stats().cache.num_cached_rows, 0);
        assert_eq!(pool.stats().num_open_files, 1);

        // Negative bounds checks.
        assert!(
            pool.gather_packed_i64(0, &[16], &mut vec![0u8; rb], &[0])
                .is_err()
        );
        assert!(
            pool.gather_packed_i64(0, &[-1], &mut vec![0u8; rb], &[0])
                .is_err()
        );
        assert!(
            pool.gather_packed_i64(3, &[0], &mut vec![0u8; rb], &[0])
                .is_err()
        );

        pool.close();
        assert!(pool.stats().closed);
        assert!(
            pool.gather_packed(0, &[0], &mut vec![0u8; rb], &[0])
                .is_err()
        );
    }

    #[cfg_attr(
        miri,
        ignore = "requires OS O_NONBLOCK/O_DIRECT/io_uring file syscalls"
    )]
    #[test]
    fn multi_field_packed_and_sharded_cat_gather() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("s1.safetensors");
        let p2 = dir.path().join("s2.safetensors");
        let a_bytes: Vec<u8> = (0..6 * 80).map(|x| (x & 0xFF) as u8).collect();
        let b_bytes: Vec<u8> = (0..4 * 80).map(|x| ((x * 5 + 11) & 0xFF) as u8).collect();
        let s_bytes: Vec<u8> = (0..10 * 4).map(|x| ((x * 13 + 3) & 0xFF) as u8).collect();
        write_multi_field_st(&p1, &[("a", &[6, 80], &a_bytes), ("s", &[10, 4], &s_bytes)]);
        write_multi_field_st(&p2, &[("b", &[4, 80], &b_bytes)]);
        let idx1 = SafetensorsIndex::open(&p1, false).unwrap();
        let idx2 = SafetensorsIndex::open(&p2, false).unwrap();
        let cat = TensorSlice::cat(&[idx1.get("a").unwrap(), idx2.get("b").unwrap()], 0).unwrap();

        let pool = RowStore::new(
            vec![vec![cat, idx1.get("s").unwrap().clone()]],
            RowStoreConfig::default(),
        )
        .unwrap();
        let (offs, total) = compute_packed_field_offsets(&[80, 4], 3).unwrap();
        let mut packed = vec![0u8; total];
        pool.gather_packed_i64(0, &[0, 5, 9], &mut packed, &offs)
            .unwrap();
        assert_eq!(&packed[offs[0]..offs[0] + 80], &a_bytes[0..80]);
        assert_eq!(
            &packed[offs[0] + 80..offs[0] + 160],
            &a_bytes[5 * 80..6 * 80]
        );
        assert_eq!(
            &packed[offs[0] + 160..offs[0] + 240],
            &b_bytes[3 * 80..4 * 80]
        );
        assert_eq!(&packed[offs[1] + 8..offs[1] + 12], &s_bytes[9 * 4..10 * 4]);
        pool.close();
    }

    #[test]
    fn distribute_proportional_never_overflows_large_u128_weights() {
        let huge = u128::MAX / 2;
        let out = distribute_proportional(&[huge, huge, huge / 2], isize::MAX as usize);
        assert_eq!(out.iter().copied().sum::<usize>(), isize::MAX as usize);
        assert!(out[0] > out[2]);
    }
}
