mod os;
mod plan;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

pub(crate) use os::{
    DIRECT_ALIGNMENT, DIRECT_ALIGNMENT_U64, advise_random, open_file_maybe_direct,
    read_direct_some, read_positional_exact,
};
pub(crate) use plan::validate_disjoint_ranges;

use self::plan::{
    ScatterSpan, ScatterWindow, align_down_u64, can_coalesce_span, expand_layout_range,
    scatter_copy_from_window,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::align_up;
use crate::io_pool::{IoPool, SendMutPointer, WorkerScratch};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout, open_regular_file};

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

struct ShardFallback {
    active: AtomicBool,
    handle: Mutex<Option<Arc<CachedHandle>>>,
}

impl ShardFallback {
    fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            handle: Mutex::new(None),
        }
    }

    fn current(&self) -> Option<Arc<CachedHandle>> {
        if !self.active.load(Ordering::Acquire) {
            return None;
        }
        self.handle.lock().clone()
    }

    fn get_or_open(
        &self,
        reader: &DirectFileReader,
        fingerprint: &FileFingerprint,
    ) -> Result<Arc<CachedHandle>> {
        let mut guard = self.handle.lock();
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let fallback = reader.open_buffered_fallback(fingerprint)?;
        *guard = Some(Arc::clone(&fallback));
        self.active.store(true, Ordering::Release);
        Ok(fallback)
    }
}

struct CachedHandle {
    fingerprint: FileFingerprint,
    file: File,
    direct: bool,
}

struct HandlePool {
    by_path: HashMap<PathBuf, Arc<CachedHandle>>,
    lru: VecDeque<PathBuf>,
}

impl HandlePool {
    fn insert(&mut self, path: PathBuf, handle: Arc<CachedHandle>) {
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

/// High-throughput positional file reader supporting Linux `O_DIRECT` and
/// Windows `FILE_FLAG_NO_BUFFERING` with automatic buffered fallback.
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

    fn get_or_open(&self, fingerprint: &FileFingerprint) -> Result<Arc<CachedHandle>> {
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
            if let Err(error) = fingerprint.validate_open_file(&handle.file) {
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

        let (file, direct) = open_file_maybe_direct(&fingerprint.path, self.enable_direct)?;
        fingerprint.validate_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fingerprint: fingerprint.clone(),
            file,
            direct,
        });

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

    /// Execute a batch of file-backed reads into disjoint ranges of `destination` in parallel
    /// via [`IoPool::get_global()`], sorting and coalescing nearby spans per shard while
    /// opening and verifying each unique shard at most once per batch.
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

    /// Execute a batch of ranged file-backed reads into disjoint ranges of `destination` in
    /// parallel, aborting cooperatively before the next window when `cancel` is set.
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
        let mut spans: Vec<ScatterSpan> = Vec::new();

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

        // Verify strict disjointness of all destination ranges before launching workers.
        validate_disjoint_ranges(&mut destination_ranges, "read_scatter_into")?;

        if spans.is_empty() {
            return Ok(());
        }

        if spans.len() > 1 {
            spans.sort_unstable_by_key(|span| (span.file_index, span.file_offset));
        }

        // Coalesce sorted spans per shard into <= WINDOW_BYTES windows.
        let mut windows: Vec<ScatterWindow> = Vec::new();
        for (index, span) in spans.iter().enumerate() {
            let span_end = span.file_offset + span.size_bytes as u64;
            if let Some(current) = windows.last_mut()
                && current.file_index == span.file_index
                && can_coalesce_span(current.start, current.end, span.file_offset, span_end)
            {
                current.end = current.end.max(span_end);
                current.span_end = index + 1;
            } else {
                windows.push(ScatterWindow {
                    file_index: span.file_index,
                    start: span.file_offset,
                    end: span_end,
                    span_start: index,
                    span_end: index + 1,
                });
            }
        }

        let base_pointer = SendMutPointer(destination.as_mut_ptr());
        let pool = IoPool::get_global();
        let mut window_start = 0usize;

        // Open/verify shards in bounded <= MAX_CACHED_HANDLES waves so 40+ shard
        // checkpoints neither thrash the handle LRU nor exceed OS FD limits.
        for batch_start in (0..unique_files.len()).step_by(MAX_CACHED_HANDLES) {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(LoaderError::State("transfer cancelled".into()));
            }
            let batch_end = (batch_start + MAX_CACHED_HANDLES).min(unique_files.len());
            let mut window_end = window_start;
            while window_end < windows.len()
                && (windows[window_end].file_index as usize) < batch_end
            {
                window_end += 1;
            }
            if window_start == window_end {
                continue;
            }
            let chunk_windows = &windows[window_start..window_end];
            let mut handles: Vec<Option<Arc<CachedHandle>>> = vec![None; batch_end - batch_start];
            let fallbacks: Vec<ShardFallback> = (0..batch_end - batch_start)
                .map(|_| ShardFallback::new())
                .collect();
            for window in chunk_windows {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Err(LoaderError::State("transfer cancelled".into()));
                }
                let local = window.file_index as usize - batch_start;
                if handles[local].is_none() {
                    handles[local] =
                        Some(self.get_or_open(unique_files[window.file_index as usize])?);
                }
            }

            pool.run_parallel(chunk_windows.len(), 1, |index, scratch| {
                if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                    return Err(LoaderError::State("transfer cancelled".into()));
                }
                let window = &chunk_windows[index];
                let file_index = window.file_index as usize;
                let local = file_index - batch_start;
                let handle = handles[local].as_ref().expect("handle opened above");
                self.read_scatter_window(
                    unique_files[file_index],
                    handle,
                    &fallbacks[local],
                    window,
                    &spans[window.span_start..window.span_end],
                    base_pointer,
                    scratch,
                )
            })?;
            window_start = window_end;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_scatter_window(
        &self,
        fingerprint: &FileFingerprint,
        handle: &Arc<CachedHandle>,
        fallback: &ShardFallback,
        window: &ScatterWindow,
        window_spans: &[ScatterSpan],
        base_pointer: SendMutPointer,
        scratch: &mut WorkerScratch,
    ) -> Result<()> {
        let window_bytes = (window.end - window.start) as usize;
        let downgraded = handle.direct.then(|| fallback.current()).flatten();
        let active = downgraded.as_ref().unwrap_or(handle);

        // Single-span fast paths avoid bounce copies when buffered or 4 KiB-aligned direct.
        if window_spans.len() == 1 {
            let span = window_spans[0];
            // SAFETY: `span` lies in bounds of `destination`, is uniquely owned by this window,
            // and `destination` stays live until `IoPool::run_parallel` drains.
            let destination_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base_pointer.0.add(span.destination_offset),
                    span.size_bytes,
                )
            };
            if !active.direct {
                return read_positional_exact(&active.file, span.file_offset, destination_slice);
            }
            let mask = DIRECT_ALIGNMENT - 1;
            if ((destination_slice.as_ptr() as usize) & mask) == 0
                && (span.file_offset & (DIRECT_ALIGNMENT_U64 - 1)) == 0
                && (span.size_bytes & mask) == 0
                && read_positional_exact(&active.file, span.file_offset, destination_slice).is_ok()
            {
                return Ok(());
            }
            // If direct `pread` into `destination_slice` failed (e.g. GPU-mapped host VM_IO/VM_PFNMAP
            // pages), fall through to `WorkerScratch` `O_DIRECT` before downgrading to buffered.
        }

        let fallback_handle = if active.direct {
            let aligned_start = align_down_u64(window.start, DIRECT_ALIGNMENT_U64);
            let skip = (window.start - aligned_start) as usize;
            let aligned_bytes = align_up(skip + window_bytes, DIRECT_ALIGNMENT);
            let bounce = scratch.prepare_bounce_mut(aligned_bytes)?;
            if let Ok(bytes_read) =
                read_direct_some(&active.file, fingerprint.size_bytes, aligned_start, bounce)
            {
                let valid_limit =
                    usize::try_from(fingerprint.size_bytes.saturating_sub(aligned_start))
                        .unwrap_or(usize::MAX);
                if bytes_read.min(valid_limit) >= skip + window_bytes {
                    scatter_copy_from_window(
                        bounce,
                        skip,
                        window.start,
                        window_spans,
                        base_pointer,
                    );
                    return Ok(());
                }
            }
            Some(fallback.get_or_open(self, fingerprint)?)
        } else {
            None
        };

        let file = &fallback_handle.as_ref().unwrap_or(active).file;
        let buffer = scratch.prepare_bounce_mut(window_bytes)?;
        read_positional_exact(file, window.start, buffer)?;
        scatter_copy_from_window(buffer, 0, window.start, window_spans, base_pointer);
        Ok(())
    }

    fn open_buffered_fallback(&self, fingerprint: &FileFingerprint) -> Result<Arc<CachedHandle>> {
        let file = open_regular_file(&fingerprint.path)?;
        fingerprint.validate_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fingerprint: fingerprint.clone(),
            file,
            direct: false,
        });
        self.handles
            .lock()
            .insert(fingerprint.path.clone(), handle.clone());
        Ok(handle)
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
