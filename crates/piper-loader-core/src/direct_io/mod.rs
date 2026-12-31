mod async_exec;
#[cfg(target_os = "linux")]
mod linux_uring;
mod os;
mod plan;
#[cfg(windows)]
mod windows_iocp;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

pub(crate) use async_exec::AsyncPageReader;
pub(crate) use os::OpenedShardFile;
pub(crate) use plan::{PlanConfig, ReadSpan, plan_read_operations, validate_disjoint_ranges};

use self::async_exec::{get_shared_direct_ring, run_operations};
use self::plan::{
    DIRECT_ASYNC_OPERATION_BYTES, POOL_BUFFERED_OPERATION_BYTES, POOL_SCATTER_OPERATION_BYTES,
    expand_layout_range,
};
use crate::error::{LoaderError, Result};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

const MAX_CACHED_HANDLES: usize = 32;

/// One file-backed read target inside [`DirectFileReader::read_scatter_into`].
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ScatterRead {
    pub(crate) fingerprint: Arc<FileFingerprint>,
    pub(crate) layout: SliceLayout,
    /// Byte offset within the caller's destination slice (`destination`).
    pub(crate) destination_offset: usize,
    pub(crate) size_bytes: usize,
}

struct HandlePool {
    by_path: HashMap<PathBuf, Arc<OpenedShardFile>>,
    lru: VecDeque<PathBuf>,
}

impl HandlePool {
    fn insert(&mut self, path: PathBuf, handle: Arc<OpenedShardFile>) {
        if let Some(position) = self.lru.iter().position(|candidate| candidate == &path) {
            self.lru.remove(position);
        }
        self.by_path.insert(path.clone(), handle);
        self.lru.push_back(path);
        while self.lru.len() > MAX_CACHED_HANDLES {
            if let Some(old) = self.lru.pop_front() {
                self.by_path.remove(&old);
            }
        }
    }
}

/// High-throughput positional file reader supporting Linux `O_DIRECT` + `io_uring` and
/// Windows `FILE_FLAG_NO_BUFFERING` with automatic `IoPool` / buffered fallback.
///
/// Retains at most 32 open handles in an LRU pool and verifies file identity
/// on open so mutated/truncated checkpoints never feed corrupt bytes to DMA.
pub(crate) struct DirectFileReader {
    enable_direct: bool,
    handles: Mutex<HandlePool>,
}

impl DirectFileReader {
    #[must_use]
    pub(crate) fn new(enable_direct: bool) -> Self {
        Self {
            enable_direct,
            handles: Mutex::new(HandlePool {
                by_path: HashMap::new(),
                lru: VecDeque::new(),
            }),
        }
    }

    /// Clear all cached OS file descriptors.
    pub(crate) fn clear_handles(&self) {
        let mut pool = self.handles.lock();
        pool.by_path.clear();
        pool.lru.clear();
    }

    fn get_or_open(&self, fingerprint: &FileFingerprint) -> Result<Arc<OpenedShardFile>> {
        let cached = {
            let mut pool = self.handles.lock();
            if let Some(existing) = pool.by_path.get(&fingerprint.path)
                && &existing.fingerprint == fingerprint
            {
                let handle = existing.clone();
                if let Some(position) = pool
                    .lru
                    .iter()
                    .position(|candidate| candidate == &fingerprint.path)
                {
                    pool.lru.remove(position);
                }
                pool.lru.push_back(fingerprint.path.clone());
                Some(handle)
            } else {
                None
            }
        };
        if let Some(handle) = cached {
            if let Err(error) = fingerprint.validate_open_file(&handle.primary) {
                let mut pool = self.handles.lock();
                if pool
                    .by_path
                    .get(&fingerprint.path)
                    .is_some_and(|current| Arc::ptr_eq(current, &handle))
                {
                    pool.by_path.remove(&fingerprint.path);
                    if let Some(position) = pool
                        .lru
                        .iter()
                        .position(|candidate| candidate == &fingerprint.path)
                    {
                        pool.lru.remove(position);
                    }
                }
                return Err(error);
            }
            return Ok(handle);
        }

        let handle = Arc::new(OpenedShardFile::open(
            fingerprint.clone(),
            self.enable_direct,
            false,
        )?);
        let mut pool = self.handles.lock();
        pool.insert(fingerprint.path.clone(), handle.clone());
        Ok(handle)
    }

    /// Read `destination.len()` exact bytes starting at `offset` from the fingerprinted file.
    #[cfg(test)]
    pub(crate) fn read_exact_at(
        &self,
        fingerprint: &FileFingerprint,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<()> {
        let size_bytes = destination.len();
        self.read_scatter_inner(
            destination,
            [(
                fingerprint,
                &SliceLayout::Contiguous { offset },
                0,
                0,
                size_bytes,
                false,
            )],
            None,
        )
    }

    /// Read a contiguous, 2-D strided, or gathered byte layout into `destination`.
    #[cfg(test)]
    pub(crate) fn read_layout(
        &self,
        fingerprint: &FileFingerprint,
        layout: &SliceLayout,
        destination: &mut [u8],
    ) -> Result<()> {
        let size_bytes = destination.len();
        self.read_scatter_inner(
            destination,
            [(fingerprint, layout, 0, 0, size_bytes, true)],
            None,
        )
    }

    /// Execute a batch of file-backed reads into disjoint ranges of `destination`, coalescing
    /// nearby spans per shard into strictly disjoint 4 KiB-aligned disk reads while opening
    /// and verifying each unique shard at most once per batch.
    #[cfg(test)]
    pub(crate) fn read_scatter_into(
        &self,
        destination: &mut [u8],
        reads: &[ScatterRead],
    ) -> Result<()> {
        self.read_scatter_inner(
            destination,
            reads.iter().map(|read| {
                (
                    read.fingerprint.as_ref(),
                    &read.layout,
                    0,
                    read.destination_offset,
                    read.size_bytes,
                    true,
                )
            }),
            None,
        )
    }

    /// Execute a batch of ranged file-backed reads into disjoint ranges of `destination`,
    /// aborting cooperatively when `cancel` is set.
    pub(crate) fn read_scatter_ranges<'a>(
        &self,
        destination: &mut [u8],
        reads: &[(
            &'a FileFingerprint,
            &'a SliceLayout,
            usize,
            usize,
            usize,
            bool,
        )],
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        self.read_scatter_inner(destination, reads.iter().copied(), cancel)
    }

    fn read_scatter_inner<'a, I>(
        &self,
        destination: &mut [u8],
        reads: I,
        cancel: Option<&AtomicBool>,
    ) -> Result<()>
    where
        I: IntoIterator<
            Item = (
                &'a FileFingerprint,
                &'a SliceLayout,
                usize,
                usize,
                usize,
                bool,
            ),
        >,
    {
        let mut unique_files: Vec<&'a FileFingerprint> = Vec::new();
        let mut file_map: HashMap<&'a FileFingerprint, u32> = HashMap::new();
        let mut last_fingerprint: Option<(*const FileFingerprint, u32)> = None;
        let mut destination_ranges: Vec<(usize, usize)> = Vec::new();
        let mut spans: Vec<ReadSpan> = Vec::new();

        for (fingerprint, layout, start_byte, destination_offset, size_bytes, require_full) in reads
        {
            let destination_end = destination_offset.checked_add(size_bytes).ok_or_else(|| {
                LoaderError::InvalidArgument("scatter destination offset + size overflowed".into())
            })?;
            if destination_end > destination.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "scatter destination range [{destination_offset}..{destination_end}) exceeds buffer length {}",
                    destination.len()
                )));
            }
            let file_index = match last_fingerprint {
                Some((pointer, index)) if std::ptr::eq(pointer, fingerprint) => index,
                _ => {
                    let index = if let Some(&existing) = file_map.get(fingerprint) {
                        existing
                    } else {
                        let next = u32::try_from(unique_files.len()).map_err(|_| {
                            LoaderError::InvalidArgument("too many unique files in batch".into())
                        })?;
                        unique_files.push(fingerprint);
                        file_map.insert(fingerprint, next);
                        next
                    };
                    last_fingerprint = Some((fingerprint, index));
                    index
                }
            };

            if size_bytes > 0 {
                destination_ranges.push((destination_offset, destination_end));
            }
            expand_layout_range(
                fingerprint,
                layout,
                start_byte,
                destination_offset,
                size_bytes,
                require_full,
                file_index,
                &mut spans,
            )?;
        }

        // Verify strict disjointness of all destination ranges before issuing parallel/async I/O.
        validate_disjoint_ranges(&mut destination_ranges, "read_scatter_into")?;

        if spans.is_empty() {
            return Ok(());
        }

        // Only probe the lazy global `io_uring` ring when `enable_direct` is active and the
        // batch is large enough to produce multiple windows (skipping tiny single-span reads).
        let direct_ring = if self.enable_direct
            && (spans.len() > 1 || spans[0].size_bytes > DIRECT_ASYNC_OPERATION_BYTES)
        {
            get_shared_direct_ring()
        } else {
            None
        };
        let max_operation_bytes = if direct_ring.is_some() {
            DIRECT_ASYNC_OPERATION_BYTES
        } else if self.enable_direct {
            POOL_SCATTER_OPERATION_BYTES
        } else {
            POOL_BUFFERED_OPERATION_BYTES
        };
        let operations =
            plan_read_operations(&mut spans, PlanConfig::scatter(max_operation_bytes))?;
        if operations.is_empty() {
            return Ok(());
        }

        let mut operation_start = 0usize;
        // Open/verify shards in bounded <= MAX_CACHED_HANDLES waves so 40+ shard
        // checkpoints neither thrash the handle LRU nor exceed OS FD limits.
        for batch_start in (0..unique_files.len()).step_by(MAX_CACHED_HANDLES) {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(LoaderError::State("transfer cancelled".into()));
            }
            let batch_end = (batch_start + MAX_CACHED_HANDLES).min(unique_files.len());
            let mut operation_end = operation_start;
            while operation_end < operations.len()
                && (operations[operation_end].file_index as usize) < batch_end
            {
                operation_end += 1;
            }
            if operation_start == operation_end {
                continue;
            }
            let chunk_operations = &operations[operation_start..operation_end];
            let mut handles: Vec<Arc<OpenedShardFile>> =
                Vec::with_capacity(batch_end - batch_start);
            for fingerprint in &unique_files[batch_start..batch_end] {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Err(LoaderError::State("transfer cancelled".into()));
                }
                handles.push(self.get_or_open(fingerprint)?);
            }

            // SAFETY: Every destination range in `spans` was validated in bounds and pairwise
            // disjoint above, and `plan_read_operations` partitions spans without overlap.
            unsafe {
                run_operations(
                    direct_ring,
                    false,
                    &handles,
                    batch_start,
                    chunk_operations,
                    &spans,
                    destination,
                    cancel,
                    true,
                )?;
            }
            operation_start = operation_end;
        }
        Ok(())
    }
}

impl FileTensor {
    /// Read this tensor's exact bytes into a new CPU buffer after verifying file identity.
    #[cfg(test)]
    pub(crate) fn read_bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes_limited(None)
    }

    /// Read this tensor's exact bytes, rejecting tensors exceeding `max_bytes`
    /// before touching disk or allocating the destination buffer.
    pub fn read_bytes_limited(&self, max_bytes: Option<u64>) -> Result<Vec<u8>> {
        if let Some(limit) = max_bytes
            && self.nbytes > limit
        {
            return Err(LoaderError::InvalidArgument(format!(
                "file tensor byte size ({}) exceeds max_bytes limit ({limit})",
                self.nbytes
            )));
        }
        let nbytes = usize::try_from(self.nbytes).map_err(|_| {
            LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
        })?;
        if nbytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "slice nbytes exceeds isize::MAX".into(),
            ));
        }
        let segments = self.segments.as_ref();
        if segments.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "empty FileTensor segments".into(),
            ));
        }
        let mut reads = Vec::with_capacity(segments.len());
        let mut destination_offset = 0usize;
        for segment in segments {
            let segment_bytes = usize::try_from(segment.nbytes).map_err(|_| {
                LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
            })?;
            let next_offset = destination_offset
                .checked_add(segment_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("concatenated slice offset overflowed".into())
                })?;
            if next_offset > nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "segment byte sum ({next_offset}) exceeds slice nbytes ({nbytes})"
                )));
            }
            if segment_bytes > 0 {
                reads.push((
                    segment.fingerprint.as_ref(),
                    &segment.layout,
                    0,
                    destination_offset,
                    segment_bytes,
                    true,
                ));
            }
            destination_offset = next_offset;
        }
        if destination_offset != nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "segment byte sum ({destination_offset}) != slice nbytes ({nbytes})"
            )));
        }
        let mut buffer = vec![0u8; nbytes];
        if !reads.is_empty() {
            DirectFileReader::new(false).read_scatter_ranges(&mut buffer, &reads, None)?;
        }
        Ok(buffer)
    }
}
