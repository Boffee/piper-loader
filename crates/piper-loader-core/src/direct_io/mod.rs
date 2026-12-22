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
    pread_direct_some, pread_exact,
};
pub(crate) use plan::check_disjoint_ranges;

use self::plan::{
    ScatterSpan, ScatterWindow, align_down_u64, can_coalesce_span, expand_layout_range,
    scatter_copy_from_window,
};
use crate::error::{LoaderError, Result};
use crate::host_memory::align_up;
use crate::io_pool::{IoPool, SendMutPtr, WorkerScratch};
use crate::safetensors::{FileFingerprint, FileTensor, SliceLayout, open_regular_file};

const MAX_CACHED_HANDLES: usize = 32;

/// One file-backed read target inside [`DirectFileReader::read_scatter_into`].
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ScatterRead {
    pub(crate) fp: Arc<FileFingerprint>,
    pub(crate) layout: SliceLayout,
    /// Byte offset within the caller's destination slice (`dst`).
    pub(crate) dst_offset: usize,
    pub(crate) len: usize,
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
        fp: &FileFingerprint,
    ) -> Result<Arc<CachedHandle>> {
        let mut guard = self.handle.lock();
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }
        let fb = reader.open_buffered_fallback(fp)?;
        *guard = Some(Arc::clone(&fb));
        self.active.store(true, Ordering::Release);
        Ok(fb)
    }
}

struct CachedHandle {
    fp: FileFingerprint,
    file: File,
    direct: bool,
}

struct HandlePool {
    by_path: HashMap<PathBuf, Arc<CachedHandle>>,
    lru: VecDeque<PathBuf>,
}

impl HandlePool {
    fn insert(&mut self, path: PathBuf, handle: Arc<CachedHandle>) {
        if let Some(pos) = self.lru.iter().position(|p| p == &path) {
            self.lru.remove(pos);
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

    fn get_or_open(&self, fp: &FileFingerprint) -> Result<Arc<CachedHandle>> {
        let cached = {
            let mut pool = self.handles.lock();
            if let Some(existing) = pool.by_path.get(&fp.path)
                && &existing.fp == fp
            {
                let h = existing.clone();
                if let Some(pos) = pool.lru.iter().position(|p| p == &fp.path) {
                    pool.lru.remove(pos);
                }
                pool.lru.push_back(fp.path.clone());
                Some(h)
            } else {
                None
            }
        };
        if let Some(h) = cached {
            if let Err(err) = fp.verify_open_file(&h.file) {
                let mut pool = self.handles.lock();
                if pool
                    .by_path
                    .get(&fp.path)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &h))
                {
                    pool.by_path.remove(&fp.path);
                    if let Some(pos) = pool.lru.iter().position(|p| p == &fp.path) {
                        pool.lru.remove(pos);
                    }
                }
                return Err(err);
            }
            return Ok(h);
        }

        let (file, direct) = open_file_maybe_direct(&fp.path, self.enable_direct)?;
        fp.verify_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fp: fp.clone(),
            file,
            direct,
        });

        let mut pool = self.handles.lock();
        pool.insert(fp.path.clone(), handle.clone());
        Ok(handle)
    }

    /// Read `dst.len()` exact bytes starting at `offset` from the fingerprinted file.
    #[cfg(test)]
    pub(crate) fn read_exact_at(
        &self,
        fp: &FileFingerprint,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_scatter_inner(
            dst,
            [(
                fp,
                &SliceLayout::Contiguous { offset },
                0,
                0,
                dst.len(),
                false,
            )],
        )
    }

    /// Read a contiguous, 2-D strided, or gathered byte layout into `dst`.
    #[cfg(test)]
    pub(crate) fn read_layout(
        &self,
        fp: &FileFingerprint,
        layout: &SliceLayout,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_scatter_inner(dst, [(fp, layout, 0, 0, dst.len(), true)])
    }

    /// Execute a batch of file-backed reads into disjoint ranges of `dst` in parallel
    /// via [`IoPool::global()`], sorting and coalescing nearby spans per shard while
    /// opening and verifying each unique shard at most once per batch.
    #[cfg(test)]
    pub(crate) fn read_scatter_into(&self, dst: &mut [u8], reads: &[ScatterRead]) -> Result<()> {
        self.read_scatter_inner(
            dst,
            reads
                .iter()
                .map(|r| (r.fp.as_ref(), &r.layout, 0, r.dst_offset, r.len, true)),
        )
    }

    /// Execute a batch of ranged file-backed reads into disjoint ranges of `dst` in parallel.
    pub(crate) fn read_scatter_ranges<'a>(
        &self,
        dst: &mut [u8],
        reads: &[(
            &'a FileFingerprint,
            &'a SliceLayout,
            usize,
            usize,
            usize,
            bool,
        )],
    ) -> Result<()> {
        self.read_scatter_inner(dst, reads.iter().copied())
    }

    fn read_scatter_inner<'a, I>(&self, dst: &mut [u8], reads: I) -> Result<()>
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
        let mut last_fp: Option<(*const FileFingerprint, u32)> = None;
        let mut dst_ranges: Vec<(usize, usize)> = Vec::new();
        let mut spans: Vec<ScatterSpan> = Vec::new();

        for (fp, layout, start_byte, dst_offset, len, require_full) in reads {
            let dst_end = dst_offset.checked_add(len).ok_or_else(|| {
                LoaderError::InvalidArgument("scatter destination offset + len overflowed".into())
            })?;
            if dst_end > dst.len() {
                return Err(LoaderError::InvalidArgument(format!(
                    "scatter destination range [{dst_offset}..{dst_end}) exceeds buffer length {}",
                    dst.len()
                )));
            }
            let file_idx = match last_fp {
                Some((ptr, idx)) if std::ptr::eq(ptr, fp) => idx,
                _ => {
                    let idx = if let Some(&existing) = file_map.get(fp) {
                        existing
                    } else {
                        let next = u32::try_from(unique_files.len()).map_err(|_| {
                            LoaderError::InvalidArgument("too many unique files in batch".into())
                        })?;
                        unique_files.push(fp);
                        file_map.insert(fp, next);
                        next
                    };
                    last_fp = Some((fp, idx));
                    idx
                }
            };

            if len > 0 {
                dst_ranges.push((dst_offset, dst_end));
            }
            expand_layout_range(
                fp,
                layout,
                start_byte,
                dst_offset,
                len,
                require_full,
                file_idx,
                &mut spans,
            )?;
        }

        // Verify strict disjointness of all destination ranges before launching workers.
        check_disjoint_ranges(&mut dst_ranges, "read_scatter_into")?;

        if spans.is_empty() {
            return Ok(());
        }

        if spans.len() > 1 {
            spans.sort_unstable_by_key(|s| (s.file_idx, s.file_offset));
        }

        // Coalesce sorted spans per shard into <= WINDOW_BYTES windows.
        let mut windows: Vec<ScatterWindow> = Vec::new();
        for (i, sp) in spans.iter().enumerate() {
            let sp_end = sp.file_offset + sp.len as u64;
            if let Some(cur) = windows.last_mut()
                && cur.file_idx == sp.file_idx
                && can_coalesce_span(cur.start, cur.end, sp.file_offset, sp_end)
            {
                cur.end = cur.end.max(sp_end);
                cur.span_end = i + 1;
            } else {
                windows.push(ScatterWindow {
                    file_idx: sp.file_idx,
                    start: sp.file_offset,
                    end: sp_end,
                    span_start: i,
                    span_end: i + 1,
                });
            }
        }

        let base_ptr = SendMutPtr(dst.as_mut_ptr());
        let pool = IoPool::global();
        let mut win_lo = 0usize;

        // Open/verify shards in bounded <= MAX_CACHED_HANDLES waves so 40+ shard
        // checkpoints neither thrash the handle LRU nor exceed OS FD limits.
        for batch_start in (0..unique_files.len()).step_by(MAX_CACHED_HANDLES) {
            let batch_end = (batch_start + MAX_CACHED_HANDLES).min(unique_files.len());
            let mut win_hi = win_lo;
            while win_hi < windows.len() && (windows[win_hi].file_idx as usize) < batch_end {
                win_hi += 1;
            }
            if win_lo == win_hi {
                continue;
            }
            let chunk_windows = &windows[win_lo..win_hi];
            let mut handles: Vec<Option<Arc<CachedHandle>>> = vec![None; batch_end - batch_start];
            let fallbacks: Vec<ShardFallback> = (0..batch_end - batch_start)
                .map(|_| ShardFallback::new())
                .collect();
            for w in chunk_windows {
                let local = w.file_idx as usize - batch_start;
                if handles[local].is_none() {
                    handles[local] = Some(self.get_or_open(unique_files[w.file_idx as usize])?);
                }
            }

            pool.parallel_for(chunk_windows.len(), 1, |idx, scratch| {
                let w = &chunk_windows[idx];
                let fidx = w.file_idx as usize;
                let local = fidx - batch_start;
                let handle = handles[local].as_ref().expect("handle opened above");
                self.exec_scatter_window(
                    unique_files[fidx],
                    handle,
                    &fallbacks[local],
                    w,
                    &spans[w.span_start..w.span_end],
                    base_ptr,
                    scratch,
                )
            })?;
            win_lo = win_hi;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_scatter_window(
        &self,
        fp: &FileFingerprint,
        handle: &Arc<CachedHandle>,
        fallback: &ShardFallback,
        w: &ScatterWindow,
        w_spans: &[ScatterSpan],
        base_ptr: SendMutPtr,
        scratch: &mut WorkerScratch,
    ) -> Result<()> {
        let win_len = (w.end - w.start) as usize;
        let downgraded = handle.direct.then(|| fallback.current()).flatten();
        let active = downgraded.as_ref().unwrap_or(handle);

        // Single-span fast paths avoid bounce copies when buffered or 4 KiB-aligned direct.
        if w_spans.len() == 1 {
            let sp = w_spans[0];
            // SAFETY: `sp` lies in bounds of `dst`, is uniquely owned by this window,
            // and `dst` stays live until `IoPool::parallel_for` drains.
            let dst_slice =
                unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(sp.dst_offset), sp.len) };
            if !active.direct {
                return pread_exact(&active.file, sp.file_offset, dst_slice);
            }
            let mask = DIRECT_ALIGNMENT - 1;
            if ((dst_slice.as_ptr() as usize) & mask) == 0
                && (sp.file_offset & (DIRECT_ALIGNMENT_U64 - 1)) == 0
                && (sp.len & mask) == 0
                && pread_exact(&active.file, sp.file_offset, dst_slice).is_ok()
            {
                return Ok(());
            }
            // If direct `pread` into `dst_slice` failed (e.g. GPU-mapped host VM_IO/VM_PFNMAP
            // pages), fall through to `WorkerScratch` `O_DIRECT` before downgrading to buffered.
        }

        let buf_handle = if active.direct {
            let aligned_start = align_down_u64(w.start, DIRECT_ALIGNMENT_U64);
            let skip = (w.start - aligned_start) as usize;
            let aligned_len = align_up(skip + win_len, DIRECT_ALIGNMENT);
            let bounce = scratch.bounce_mut(aligned_len)?;
            if let Ok(got) = pread_direct_some(&active.file, fp.len, aligned_start, bounce) {
                let valid_limit =
                    usize::try_from(fp.len.saturating_sub(aligned_start)).unwrap_or(usize::MAX);
                if got.min(valid_limit) >= skip + win_len {
                    scatter_copy_from_window(bounce, skip, w.start, w_spans, base_ptr);
                    return Ok(());
                }
            }
            Some(fallback.get_or_open(self, fp)?)
        } else {
            None
        };

        let file = &buf_handle.as_ref().unwrap_or(active).file;
        let buf = scratch.bounce_mut(win_len)?;
        pread_exact(file, w.start, buf)?;
        scatter_copy_from_window(buf, 0, w.start, w_spans, base_ptr);
        Ok(())
    }

    fn open_buffered_fallback(&self, fp: &FileFingerprint) -> Result<Arc<CachedHandle>> {
        let file = open_regular_file(&fp.path)?;
        fp.verify_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fp: fp.clone(),
            file,
            direct: false,
        });
        self.handles.lock().insert(fp.path.clone(), handle.clone());
        Ok(handle)
    }
}

impl FileTensor {
    /// Read this tensor's exact bytes into a new CPU buffer after verifying file identity.
    #[cfg(test)]
    pub(crate) fn read_bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes_bounded(None)
    }

    /// Read this tensor's exact bytes, rejecting tensors exceeding `max_bytes`
    /// before touching disk or allocating the destination buffer.
    pub fn read_bytes_bounded(&self, max_bytes: Option<u64>) -> Result<Vec<u8>> {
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
        let segs = self.segments.as_ref();
        if segs.is_empty() {
            return Err(LoaderError::InvalidArgument(
                "empty FileTensor segments".into(),
            ));
        }
        let mut reads = Vec::with_capacity(segs.len());
        let mut dst_off = 0usize;
        for seg in segs {
            let seg_len = usize::try_from(seg.nbytes).map_err(|_| {
                LoaderError::InvalidArgument("slice nbytes exceeds addressable memory".into())
            })?;
            let next_off = dst_off.checked_add(seg_len).ok_or_else(|| {
                LoaderError::InvalidArgument("concatenated slice offset overflowed".into())
            })?;
            if next_off > nbytes {
                return Err(LoaderError::InvalidArgument(format!(
                    "segment byte sum ({next_off}) exceeds slice nbytes ({nbytes})"
                )));
            }
            if seg_len > 0 {
                reads.push((seg.fp.as_ref(), &seg.layout, 0, dst_off, seg_len, true));
            }
            dst_off = next_off;
        }
        if dst_off != nbytes {
            return Err(LoaderError::InvalidArgument(format!(
                "segment byte sum ({dst_off}) != slice nbytes ({nbytes})"
            )));
        }
        let mut buf = vec![0u8; nbytes];
        if !reads.is_empty() {
            DirectFileReader::new(false).read_scatter_ranges(&mut buf, &reads)?;
        }
        Ok(buf)
    }
}
