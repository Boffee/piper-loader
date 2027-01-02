mod async_exec;
#[cfg(target_os = "linux")]
mod linux_uring;
mod os;
mod plan;
#[cfg(windows)]
mod windows_iocp;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

pub(crate) use async_exec::AsyncPageReader;
pub(crate) use os::OpenedShardFile;
pub(crate) use plan::{PlanConfig, ReadSpan, plan_read_operations, validate_disjoint_ranges};

use self::async_exec::{
    has_shared_direct_ring, run_operations_with_guard, try_acquire_direct_ring,
};
use self::plan::{
    DIRECT_ASYNC_OPERATION_BYTES, POOL_BUFFERED_OPERATION_BYTES, POOL_SCATTER_OPERATION_BYTES,
    expand_layout_range, validate_disjoint_buffer_ranges,
};
use crate::error::{LoaderError, Result};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout};

const MAX_CACHED_HANDLES: usize = 32;

/// One file-backed read target inside [`DirectFileReader::read_scatter_ranges`] /
/// [`DirectFileReader::read_scatter_buffers`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct FileRead<'a> {
    pub(crate) fingerprint: &'a FileFingerprint,
    pub(crate) layout: &'a SliceLayout,
    pub(crate) start_byte: usize,
    pub(crate) destination_index: usize,
    pub(crate) destination_offset: usize,
    pub(crate) size_bytes: usize,
    pub(crate) require_full: bool,
}

/// 32-entry LRU open-file pool (stored MRU-first; zero `PathBuf` clones on hit).
struct HandlePool {
    entries: Vec<Arc<OpenedShardFile>>,
}

impl HandlePool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn get(&mut self, fingerprint: &FileFingerprint) -> Option<Arc<OpenedShardFile>> {
        let position = self
            .entries
            .iter()
            .position(|entry| entry.fingerprint() == fingerprint)?;
        if position > 0 {
            self.entries[..=position].rotate_right(1);
        }
        Some(Arc::clone(&self.entries[0]))
    }

    fn insert(&mut self, handle: Arc<OpenedShardFile>) {
        if let Some(position) = self
            .entries
            .iter()
            .position(|entry| entry.fingerprint().path == handle.fingerprint().path)
        {
            self.entries.remove(position);
        } else if self.entries.len() >= MAX_CACHED_HANDLES {
            self.entries.pop();
        }
        self.entries.insert(0, handle);
    }

    fn remove_matching(&mut self, handle: &Arc<OpenedShardFile>) {
        self.entries.retain(|current| !Arc::ptr_eq(current, handle));
    }
}

/// High-throughput positional file reader supporting Linux `O_DIRECT` + `io_uring` and
/// Windows `FILE_FLAG_NO_BUFFERING` with automatic `IoPool` / buffered fallback.
///
/// Retains at most 32 open handles in an LRU pool (stored MRU-first) and verifies file identity
/// on open so mutated/truncated checkpoints never feed corrupt bytes to DMA.
pub(crate) struct DirectFileReader {
    direct_io: bool,
    handles: Mutex<HandlePool>,
}

impl DirectFileReader {
    #[must_use]
    pub(crate) fn new(direct_io: bool) -> Self {
        Self {
            direct_io,
            handles: Mutex::new(HandlePool::new()),
        }
    }

    /// Clear all cached OS file descriptors.
    pub(crate) fn clear_handles(&self) {
        self.handles.lock().entries.clear();
    }

    fn get_or_open(&self, fingerprint: &FileFingerprint) -> Result<Arc<OpenedShardFile>> {
        let cached = self.handles.lock().get(fingerprint);
        if let Some(handle) = cached {
            if let Err(error) = handle.validate(fingerprint) {
                self.handles.lock().remove_matching(&handle);
                return Err(error);
            }
            return Ok(handle);
        }

        let handle = Arc::new(OpenedShardFile::open(
            fingerprint.clone(),
            self.direct_io,
            false,
        )?);
        self.handles.lock().insert(Arc::clone(&handle));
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
        let layout = SliceLayout::Contiguous { offset };
        let read = FileRead {
            fingerprint,
            layout: &layout,
            start_byte: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: destination.len(),
            require_full: false,
        };
        self.read_scatter_buffers(&mut [destination], &[read])
    }

    /// Read a contiguous, 2-D strided, or gathered byte layout into `destination`.
    #[cfg(test)]
    pub(crate) fn read_layout(
        &self,
        fingerprint: &FileFingerprint,
        layout: &SliceLayout,
        destination: &mut [u8],
    ) -> Result<()> {
        let read = FileRead {
            fingerprint,
            layout,
            start_byte: 0,
            destination_index: 0,
            destination_offset: 0,
            size_bytes: destination.len(),
            require_full: true,
        };
        self.read_scatter_buffers(&mut [destination], &[read])
    }

    /// Execute a batch of ranged file-backed reads into disjoint ranges of `destination`.
    pub(crate) fn read_scatter_ranges(
        &self,
        destination: &mut [u8],
        reads: &[FileRead<'_>],
    ) -> Result<()> {
        self.read_scatter_buffers(&mut [destination], reads)
    }

    /// Execute a batch of ranged file-backed reads into disjoint ranges across `destinations`,
    /// coalescing nearby spans per shard into strictly disjoint 4 KiB-aligned disk reads while
    /// opening and verifying each unique shard at most once per batch.
    pub(crate) fn read_scatter_buffers(
        &self,
        destinations: &mut [&mut [u8]],
        reads: &[FileRead<'_>],
    ) -> Result<()> {
        let mut unique_files: Vec<&FileFingerprint> = Vec::new();
        let mut file_map: HashMap<&FileFingerprint, u32> = HashMap::new();
        let mut last_fingerprint: Option<(*const FileFingerprint, u32)> = None;
        let mut destination_ranges: Vec<(u32, usize, usize)> = Vec::new();
        let mut spans: Vec<ReadSpan> = Vec::new();

        for read in reads {
            let destination_len = destinations
                .get(read.destination_index)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument(format!(
                        "scatter destination_index {} out of bounds ({})",
                        read.destination_index,
                        destinations.len()
                    ))
                })?
                .len();
            let destination_index = u32::try_from(read.destination_index).map_err(|_| {
                LoaderError::InvalidArgument("too many destination buffers in scatter batch".into())
            })?;
            let destination_end = read
                .destination_offset
                .checked_add(read.size_bytes)
                .ok_or_else(|| {
                    LoaderError::InvalidArgument(
                        "scatter destination offset + size overflowed".into(),
                    )
                })?;
            if destination_end > destination_len {
                return Err(LoaderError::InvalidArgument(format!(
                    "scatter destination range [{}..{destination_end}) exceeds buffer length {destination_len}",
                    read.destination_offset
                )));
            }
            let file_index = match last_fingerprint {
                Some((pointer, index)) if std::ptr::eq(pointer, read.fingerprint) => index,
                _ => {
                    let index = if let Some(&existing) = file_map.get(read.fingerprint) {
                        existing
                    } else {
                        let next = u32::try_from(unique_files.len()).map_err(|_| {
                            LoaderError::InvalidArgument("too many unique files in batch".into())
                        })?;
                        unique_files.push(read.fingerprint);
                        file_map.insert(read.fingerprint, next);
                        next
                    };
                    last_fingerprint = Some((read.fingerprint, index));
                    index
                }
            };

            if read.size_bytes > 0 {
                destination_ranges.push((
                    destination_index,
                    read.destination_offset,
                    destination_end,
                ));
            }
            expand_layout_range(
                read.fingerprint,
                read.layout,
                read.start_byte,
                destination_index,
                read.destination_offset,
                read.size_bytes,
                read.require_full,
                file_index,
                &mut spans,
            )?;
        }

        // Verify strict disjointness of all destination ranges before issuing parallel/async I/O.
        validate_disjoint_buffer_ranges(&mut destination_ranges, "read_scatter_buffers")?;

        if spans.is_empty() {
            return Ok(());
        }

        // Only probe the lazy global `io_uring` pool when `direct_io` is active and the
        // batch is large enough to produce multiple windows (skipping tiny single-span reads).
        let use_direct_ring = self.direct_io
            && (spans.len() > 1 || spans[0].size_bytes > DIRECT_ASYNC_OPERATION_BYTES)
            && has_shared_direct_ring();
        let max_operation_bytes = if use_direct_ring {
            DIRECT_ASYNC_OPERATION_BYTES
        } else if self.direct_io {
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
                handles.push(self.get_or_open(fingerprint)?);
            }

            let ring_guard = if use_direct_ring && chunk_operations.len() > 1 {
                try_acquire_direct_ring(chunk_operations)
            } else {
                None
            };
            // SAFETY: Every destination range in `spans` was validated in bounds and pairwise
            // disjoint above, and `plan_read_operations` partitions spans without overlap.
            unsafe {
                run_operations_with_guard(
                    ring_guard,
                    &handles,
                    batch_start,
                    chunk_operations,
                    &spans,
                    destinations,
                )?;
            }
            operation_start = operation_end;
        }
        Ok(())
    }
}

impl FileTensor {
    fn build_file_reads(&self, max_bytes: Option<u64>) -> Result<(usize, Vec<FileRead<'_>>)> {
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
                reads.push(FileRead {
                    fingerprint: segment.fingerprint.as_ref(),
                    layout: &segment.layout,
                    start_byte: 0,
                    destination_index: 0,
                    destination_offset,
                    size_bytes: segment_bytes,
                    require_full: true,
                });
            }
            destination_offset = next_offset;
        }
        if destination_offset != nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "segment byte sum ({destination_offset}) != slice nbytes ({nbytes})"
            )));
        }
        Ok((nbytes, reads))
    }

    /// Read this tensor's exact bytes into a new CPU buffer after verifying file identity.
    #[cfg(test)]
    pub(crate) fn read_bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes_limited(None)
    }

    /// Read this tensor's exact bytes into a caller-provided `destination` slice, rejecting
    /// tensors exceeding `max_bytes` or mismatched destination lengths before touching disk.
    pub fn read_into(&self, destination: &mut [u8], max_bytes: Option<u64>) -> Result<()> {
        let (nbytes, reads) = self.build_file_reads(max_bytes)?;
        if destination.len() != nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "destination byte length ({}) != file tensor byte size ({nbytes})",
                destination.len()
            )));
        }
        if !reads.is_empty() {
            DirectFileReader::new(false).read_scatter_ranges(destination, &reads)?;
        }
        Ok(())
    }

    /// Validate `max_bytes` and exact byte length before touching `destination`, then
    /// zero-initialize and read this tensor's exact bytes into a raw writable CPU pointer
    /// (safe even when `destination` points to uninitialized memory such as `torch.empty`).
    ///
    /// # Safety
    /// If `destination_bytes > 0`, `destination` must be non-null and exclusively writable for
    /// `destination_bytes <= isize::MAX` bytes for the duration of this call.
    pub unsafe fn read_into_raw(
        &self,
        destination: *mut u8,
        destination_bytes: usize,
        max_bytes: Option<u64>,
    ) -> Result<()> {
        if destination_bytes > isize::MAX as usize {
            return Err(LoaderError::InvalidArgument(
                "destination_bytes exceeds isize::MAX".into(),
            ));
        }
        if destination_bytes > 0
            && (destination.is_null()
                || (destination as usize)
                    .checked_add(destination_bytes)
                    .is_none())
        {
            return Err(LoaderError::InvalidArgument(
                "destination pointer must be non-null and non-wrapping".into(),
            ));
        }
        let (nbytes, reads) = self.build_file_reads(max_bytes)?;
        if destination_bytes != nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "destination byte length ({destination_bytes}) != file tensor byte size ({nbytes})"
            )));
        }
        if reads.is_empty() {
            return Ok(());
        }
        // SAFETY: `destination_bytes == nbytes > 0` (`!reads.is_empty()`) and `<= isize::MAX`;
        // caller guarantees `destination` is non-null and exclusively writable for
        // `destination_bytes` bytes. Zero-initializing first satisfies `&mut [u8]` validity.
        let buffer = unsafe {
            std::ptr::write_bytes(destination, 0, destination_bytes);
            std::slice::from_raw_parts_mut(destination, destination_bytes)
        };
        DirectFileReader::new(false).read_scatter_ranges(buffer, &reads)
    }

    /// Read this tensor's exact bytes, rejecting tensors exceeding `max_bytes`
    /// before touching disk or allocating the destination buffer.
    pub fn read_bytes_limited(&self, max_bytes: Option<u64>) -> Result<Vec<u8>> {
        let (nbytes, reads) = self.build_file_reads(max_bytes)?;
        let mut buffer = vec![0u8; nbytes];
        if !reads.is_empty() {
            DirectFileReader::new(false).read_scatter_ranges(&mut buffer, &reads)?;
        }
        Ok(buffer)
    }
}
