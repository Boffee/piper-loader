use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::host_memory::align_up;
use crate::io_pool::{IoPool, SendMutPtr, WorkerScratch};
use crate::safetensors::{FileFingerprint, SliceLayout, TensorSlice, open_regular_file};

pub(crate) const DIRECT_ALIGNMENT: usize = 4096;
pub(crate) const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;
/// Coalescing window & gap ceilings for all positional reads: keeps each worker's
/// aligned bounce buffer under `IoPool`'s 1 MiB retention cap and allows high
/// multi-worker parallelism even within a 4 MiB GPU `IoBufferRing` slot.
const WINDOW_BYTES: usize = 512 * 1024;
const MAX_GAP_BYTES: u64 = 64 * 1024;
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

#[derive(Clone, Copy)]
struct ScatterSpan {
    file_idx: u32,
    file_offset: u64,
    dst_offset: usize,
    len: usize,
}

struct ScatterWindow {
    file_idx: u32,
    start: u64,
    end: u64,
    span_start: usize,
    span_end: usize,
}

/// Reject overlapping `[start..end)` destination ranges before parallel or GPU writes.
pub(crate) fn check_disjoint_ranges(ranges: &mut [(usize, usize)], label: &str) -> Result<()> {
    if ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(LoaderError::InvalidArgument(format!(
                    "overlapping destination ranges in {label}: [{}..{}) and [{}..{})",
                    pair[0].0, pair[0].1, pair[1].0, pair[1].1
                )));
            }
        }
    }
    Ok(())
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

#[inline]
const fn align_down_u64(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    value & !(align - 1)
}

#[inline]
fn can_coalesce_span(win_start: u64, win_end: u64, off: u64, end: u64) -> bool {
    off >= win_start
        && off <= win_end.saturating_add(MAX_GAP_BYTES)
        && end.max(win_end) - win_start <= WINDOW_BYTES as u64
}

fn push_chunked_span(
    spans: &mut Vec<ScatterSpan>,
    file_idx: u32,
    mut file_offset: u64,
    mut dst_offset: usize,
    mut rem: usize,
) {
    while rem > 0 {
        let take = rem.min(WINDOW_BYTES);
        spans.push(ScatterSpan {
            file_idx,
            file_offset,
            dst_offset,
            len: take,
        });
        file_offset += take as u64;
        dst_offset += take;
        rem -= take;
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_layout_range(
    fp: &FileFingerprint,
    layout: &SliceLayout,
    start_byte: usize,
    dst_offset: usize,
    len: usize,
    require_full: bool,
    file_idx: u32,
    spans: &mut Vec<ScatterSpan>,
) -> Result<()> {
    let end_byte = start_byte.checked_add(len).ok_or_else(|| {
        LoaderError::InvalidArgument("layout read range start + len overflowed".into())
    })?;
    match layout {
        SliceLayout::Contiguous { offset } => {
            let off = offset.checked_add(start_byte as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("contiguous layout offset overflowed".into())
            })?;
            if len == 0 {
                return Ok(());
            }
            let end = off.checked_add(len as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("read offset + length overflowed".into())
            })?;
            if end > fp.len {
                return Err(LoaderError::Checkpoint(format!(
                    "read range [{off}, {end}) exceeds file length {}",
                    fp.len
                )));
            }
            push_chunked_span(spans, file_idx, off, dst_offset, len);
            Ok(())
        }
        SliceLayout::Strided2D {
            offset,
            chunk_bytes,
            stride_bytes,
            num_chunks,
        } => {
            let total = chunk_bytes.checked_mul(*num_chunks).ok_or_else(|| {
                LoaderError::InvalidArgument("strided layout byte size overflowed".into())
            })?;
            if (require_full && len != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "strided layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if len == 0 {
                return Ok(());
            }
            let first_end = offset.checked_add(*chunk_bytes as u64).ok_or_else(|| {
                LoaderError::InvalidArgument("strided layout range overflowed".into())
            })?;
            let last_end = ((*num_chunks - 1) as u64)
                .checked_mul(*stride_bytes)
                .and_then(|d| offset.checked_add(d))
                .and_then(|o| o.checked_add(*chunk_bytes as u64))
                .ok_or_else(|| {
                    LoaderError::InvalidArgument("strided layout end overflowed".into())
                })?;
            if first_end > fp.len || last_end > fp.len {
                return Err(LoaderError::Checkpoint(format!(
                    "strided read end ({}) exceeds file length {}",
                    first_end.max(last_end),
                    fp.len
                )));
            }
            let (mut rem, mut chunk_idx, mut in_chunk, mut cur_dst) = (
                len,
                start_byte / *chunk_bytes,
                start_byte % *chunk_bytes,
                dst_offset,
            );
            while rem > 0 {
                let take = (*chunk_bytes - in_chunk).min(rem);
                let off = *offset + (chunk_idx as u64) * *stride_bytes + in_chunk as u64;
                push_chunked_span(spans, file_idx, off, cur_dst, take);
                cur_dst += take;
                rem -= take;
                chunk_idx += 1;
                in_chunk = 0;
            }
            Ok(())
        }
        SliceLayout::Gather { spans: gspans } => {
            let mut total = 0usize;
            for &(off, slen) in gspans.iter() {
                total = total.checked_add(slen).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather layout byte size overflowed".into())
                })?;
                let end = off.checked_add(slen as u64).ok_or_else(|| {
                    LoaderError::InvalidArgument("gather span offset overflowed".into())
                })?;
                if end > fp.len {
                    return Err(LoaderError::Checkpoint(format!(
                        "gather read range [{off}, {end}) exceeds file length {}",
                        fp.len
                    )));
                }
            }
            if (require_full && len != total) || end_byte > total {
                return Err(LoaderError::InvalidArgument(format!(
                    "gather layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                )));
            }
            if len == 0 {
                return Ok(());
            }
            let (mut pos, mut cur_dst) = (0usize, dst_offset);
            for &(off, slen) in gspans.iter() {
                let sp_end = pos + slen;
                if sp_end > start_byte && pos < end_byte {
                    let lo = start_byte.max(pos);
                    let hi = end_byte.min(sp_end);
                    let take = hi - lo;
                    push_chunked_span(spans, file_idx, off + (lo - pos) as u64, cur_dst, take);
                    cur_dst += take;
                }
                pos = sp_end;
                if pos >= end_byte {
                    break;
                }
            }
            Ok(())
        }
    }
}

#[inline]
fn scatter_copy_from_window(
    stage: &[u8],
    skip: usize,
    win_start: u64,
    w_spans: &[ScatterSpan],
    base_ptr: SendMutPtr,
) {
    for sp in w_spans {
        let rel = skip + (sp.file_offset - win_start) as usize;
        // SAFETY: `sp` lies in bounds of `dst`, is strictly disjoint from every other
        // span in this batch, and `dst` remains live until `IoPool::parallel_for` drains.
        let dst_slice =
            unsafe { std::slice::from_raw_parts_mut(base_ptr.0.add(sp.dst_offset), sp.len) };
        dst_slice.copy_from_slice(&stage[rel..rel + sp.len]);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn open_file_maybe_direct(
    path: &std::path::Path,
    enable_direct: bool,
) -> Result<(File, bool)> {
    use std::os::unix::fs::OpenOptionsExt;
    if enable_direct
        && let Ok(f) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_NONBLOCK)
            .open(path)
    {
        if f.metadata()?.is_file() {
            return Ok((f, true));
        }
        return Err(LoaderError::Checkpoint(format!(
            "checkpoint path is not a regular file: {}",
            path.display()
        )));
    }
    Ok((open_regular_file(path)?, false))
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) fn open_file_maybe_direct(
    path: &std::path::Path,
    _enable_direct: bool,
) -> Result<(File, bool)> {
    Ok((open_regular_file(path)?, false))
}

#[cfg(windows)]
pub(crate) fn open_file_maybe_direct(
    path: &std::path::Path,
    enable_direct: bool,
) -> Result<(File, bool)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
    if enable_direct
        && let Ok(f) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
    {
        if f.metadata()?.is_file() {
            return Ok((f, true));
        }
        return Err(LoaderError::Checkpoint(format!(
            "checkpoint path is not a regular file: {}",
            path.display()
        )));
    }
    Ok((open_regular_file(path)?, false))
}

pub(crate) fn advise_random(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `file` is a valid open regular file descriptor.
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

#[cfg(unix)]
fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    loop {
        match file.read_at(dst, offset) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

#[cfg(windows)]
fn pread_once(file: &File, offset: u64, dst: &mut [u8]) -> Result<usize> {
    use std::os::windows::fs::FileExt;
    loop {
        match file.seek_read(dst, offset) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

fn pread_some(file: &File, offset: u64, dst: &mut [u8]) -> Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        let n = pread_once(file, offset + total as u64, &mut dst[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

/// Positional read loop safe for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` where
/// reading past an unaligned EOF returns a short unaligned tail (`< dst.len()`).
/// Issuing a second read at that unaligned offset/pointer would fail with
/// `EINVAL` / `ERROR_INVALID_PARAMETER`, so stop at EOF or any unaligned boundary.
pub(crate) fn pread_direct_some(
    file: &File,
    file_len: u64,
    offset: u64,
    dst: &mut [u8],
) -> Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        let n = pread_once(file, offset + total as u64, &mut dst[total..])?;
        if n == 0 {
            break;
        }
        total += n;
        if offset.saturating_add(total as u64) >= file_len || (total & (DIRECT_ALIGNMENT - 1)) != 0
        {
            break;
        }
    }
    Ok(total)
}

pub(crate) fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> Result<()> {
    let got = pread_some(file, offset, dst)?;
    if got != dst.len() {
        return Err(LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("short positional read: got {got}, expected {}", dst.len()),
        )));
    }
    Ok(())
}

impl TensorSlice {
    /// Read this slice's exact bytes into a new CPU buffer after verifying file identity.
    #[cfg(test)]
    pub(crate) fn read_bytes(&self) -> Result<Vec<u8>> {
        self.read_bytes_bounded(None)
    }

    /// Read this slice's exact bytes, rejecting slices exceeding `max_bytes`
    /// before touching disk or allocating the destination buffer.
    pub fn read_bytes_bounded(&self, max_bytes: Option<u64>) -> Result<Vec<u8>> {
        if let Some(limit) = max_bytes
            && self.nbytes > limit
        {
            return Err(LoaderError::InvalidArgument(format!(
                "slice byte size ({}) exceeds max_bytes limit ({limit})",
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
                "empty TensorSlice segments".into(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_memory::AlignedRegion;
    use std::io::Write;

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn reads_aligned_and_unaligned_slices_with_direct_or_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("weights.bin");
        let data: Vec<u8> = (0..16384u32)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = FileFingerprint::from_path(&p).unwrap();

        let reader = DirectFileReader::new(true);
        // Unaligned offset + unaligned length.
        let mut out = vec![0u8; 5000];
        reader.read_exact_at(&fp, 137, &mut out).unwrap();
        assert_eq!(&out[..], &data[137..5137]);

        // Aligned 4 KiB read straight into an AlignedRegion.
        let mut aligned = AlignedRegion::allocate(8192).unwrap();
        // SAFETY: `aligned` owns a live 8192-byte page-aligned allocation uniquely borrowed here.
        let slice = unsafe { std::slice::from_raw_parts_mut(aligned.as_mut_ptr(), 8192) };
        reader.read_exact_at(&fp, 4096, slice).unwrap();
        assert_eq!(slice, &data[4096..12288]);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn reads_strided_and_gather_layouts_across_multiple_windows() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("strided.bin");
        // > 5 MiB so a strided layout forces multiple 4 MiB windows AND an oversized > 4 MiB span.
        let total_len = 5 * 1024 * 1024 + 137;
        let data: Vec<u8> = (0..total_len)
            .map(|i: usize| ((i.wrapping_mul(17) ^ (i >> 9)) & 0xFF) as u8)
            .collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = FileFingerprint::from_path(&p).unwrap();

        for enable_direct in [false, true] {
            let reader = DirectFileReader::new(enable_direct);

            // Strided2D starting at unaligned offset 73, 1024 rows, stride 4096, chunk 1537.
            let num_chunks = 1024usize;
            let stride = 4096u64;
            let chunk = 1537usize;
            let offset = 73u64;
            let strided = SliceLayout::Strided2D {
                offset,
                chunk_bytes: chunk,
                stride_bytes: stride,
                num_chunks,
            };
            let mut out = vec![0u8; num_chunks * chunk];
            reader.read_layout(&fp, &strided, &mut out).unwrap();
            let mut expected = Vec::with_capacity(out.len());
            for r in 0..num_chunks {
                let s = (offset + (r as u64) * stride) as usize;
                expected.extend_from_slice(&data[s..s + chunk]);
            }
            assert_eq!(out, expected);

            // Gather with variable lengths, large gap (> 64 KiB), non-monotonic span,
            // and one oversized span (> 4 MiB).
            let spans: Vec<(u64, usize)> = vec![
                (19, 100),
                (500, 333),
                (400_000, 777), // > MAX_GAP_BYTES -> new window
                (120, 50),      // non-monotonic -> sorted & coalesced
                (512, 4 * 1024 * 1024 + 1024),
            ];
            let gather_len: usize = spans.iter().map(|&(_, l)| l).sum();
            let gather = SliceLayout::Gather {
                spans: Arc::from(spans.clone()),
            };
            let mut g_out = vec![0u8; gather_len];
            reader.read_layout(&fp, &gather, &mut g_out).unwrap();
            let mut g_exp = Vec::with_capacity(gather_len);
            for (off, len) in spans {
                g_exp.extend_from_slice(&data[off as usize..off as usize + len]);
            }
            assert_eq!(g_out, g_exp);
        }
    }

    #[test]
    fn coalesces_strided_spans_into_bounded_windows() {
        let count_windows = |rows: u64| -> usize {
            let mut windows = 0usize;
            let mut win_start = 0u64;
            let mut win_end = 0u64;
            let mut open = false;
            for r in 0..rows {
                let off = 128 + r * 4096;
                let end = off + 2048;
                if open && !can_coalesce_span(win_start, win_end, off, end) {
                    windows += 1;
                    open = false;
                }
                if !open {
                    win_start = off;
                    win_end = end;
                    open = true;
                } else {
                    win_end = win_end.max(end);
                }
            }
            if open {
                windows += 1;
            }
            windows
        };
        // 120 rows × stride 4096 (~491 KiB < 512 KiB) -> 1 coalesced window!
        assert_eq!(count_windows(120), 1);
        // 200 rows × stride 4096 (~819 KiB) -> 2 coalesced windows (not 200)!
        assert_eq!(count_windows(200), 2);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn direct_eof_tail_read_does_not_downgrade_direct_handle() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("unaligned_eof.bin");
        // Length 9000 is intentionally NOT a 4 KiB multiple so reading near EOF
        // causes aligned_start + aligned_len > file_len.
        let data: Vec<u8> = (0..9000usize).map(|i| ((i * 13) & 0xFF) as u8).collect();
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = FileFingerprint::from_path(&p).unwrap();

        let reader = DirectFileReader::new(true);
        let initial_direct = reader.get_or_open(&fp).unwrap().direct;

        // Read right up to EOF via read_exact_at and via multi-span windowed read_layout.
        let mut tail = vec![0u8; 500];
        reader.read_exact_at(&fp, 8500, &mut tail).unwrap();
        assert_eq!(&tail[..], &data[8500..9000]);

        let strided = SliceLayout::Strided2D {
            offset: 8000,
            chunk_bytes: 100,
            stride_bytes: 200,
            num_chunks: 5, // ends at 8000 + 4*200 + 100 = 8900 (inside final 4 KiB block)
        };
        let mut out = vec![0u8; 500];
        reader.read_layout(&fp, &strided, &mut out).unwrap();
        for r in 0..5 {
            assert_eq!(
                &out[r * 100..(r + 1) * 100],
                &data[8000 + r * 200..8000 + r * 200 + 100]
            );
        }

        // If the filesystem supports O_DIRECT, handle must STILL be direct (not downgraded!).
        let after_direct = reader.handles.lock().by_path[&fp.path].direct;
        assert_eq!(after_direct, initial_direct);
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn cached_handle_detects_in_place_file_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mutable.bin");
        let data = vec![0xAAu8; 4096];
        File::create(&p).unwrap().write_all(&data).unwrap();
        let fp = FileFingerprint::from_path(&p).unwrap();

        let reader = DirectFileReader::new(true);
        let mut buf = vec![0u8; 64];
        reader.read_exact_at(&fp, 0, &mut buf).unwrap();
        assert_eq!(buf, vec![0xAAu8; 64]);
        assert!(reader.handles.lock().by_path.contains_key(&fp.path));

        // Mutate in place (change length) while handle is cached; next read must fail closed
        // and evict the stale cached handle.
        let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.set_len(2048).unwrap();
        drop(f);

        let err = reader.read_exact_at(&fp, 0, &mut buf).unwrap_err();
        assert!(matches!(err, LoaderError::Checkpoint(_)));
        assert!(!reader.handles.lock().by_path.contains_key(&fp.path));
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn read_scatter_into_parallel_40_shards_layouts_and_oversized() {
        let dir = tempfile::tempdir().unwrap();
        let num_shards = 40usize; // > MAX_CACHED_HANDLES (32)
        let mut fps = Vec::with_capacity(num_shards);
        let mut shard_data = Vec::with_capacity(num_shards);
        for s in 0..num_shards {
            let p = dir.path().join(format!("shard_{s:02}.bin"));
            // Shard 0 is > WINDOW_BYTES to also exercise oversized span chunking.
            let len = if s == 0 {
                WINDOW_BYTES + 12_345
            } else {
                16_384 + s * 37
            };
            let data: Vec<u8> = (0..len)
                .map(|i| (((i * 31) ^ (s * 17) ^ (i >> 7)) & 0xFF) as u8)
                .collect();
            File::create(&p).unwrap().write_all(&data).unwrap();
            fps.push(Arc::new(FileFingerprint::from_path(&p).unwrap()));
            shard_data.push(data);
        }

        for enable_direct in [false, true] {
            let reader = DirectFileReader::new(enable_direct);
            let mut reads = Vec::new();
            let mut expected = Vec::new();
            let mut cursor = 0usize;

            // Oversized contiguous read (> WINDOW_BYTES) from shard 0.
            let big_off = 137usize;
            let big_len = WINDOW_BYTES + 4097;
            reads.push(ScatterRead {
                fp: Arc::clone(&fps[0]),
                layout: SliceLayout::Contiguous {
                    offset: big_off as u64,
                },
                dst_offset: cursor,
                len: big_len,
            });
            expected.extend_from_slice(&shard_data[0][big_off..big_off + big_len]);
            cursor += big_len;

            // Mix unaligned contiguous, duplicate source offsets, Strided2D, and Gather across 40 shards
            // registered in reverse shard order so sorting + coalescing + shard batching are exercised.
            for s in (0..num_shards).rev() {
                // Two adjacent small slices + one duplicate source offset into distinct destinations.
                for &(off, len) in &[(73usize, 311usize), (410, 509), (73, 311)] {
                    reads.push(ScatterRead {
                        fp: Arc::clone(&fps[s]),
                        layout: SliceLayout::Contiguous { offset: off as u64 },
                        dst_offset: cursor,
                        len,
                    });
                    expected.extend_from_slice(&shard_data[s][off..off + len]);
                    cursor += len;
                }
                // Strided2D slice.
                let st_off = 1024usize;
                let (chunk, stride, rows) = (120usize, 256usize, 8usize);
                reads.push(ScatterRead {
                    fp: Arc::clone(&fps[s]),
                    layout: SliceLayout::strided_2d(st_off as u64, chunk, stride as u64, rows),
                    dst_offset: cursor,
                    len: chunk * rows,
                });
                for r in 0..rows {
                    let o = st_off + r * stride;
                    expected.extend_from_slice(&shard_data[s][o..o + chunk]);
                }
                cursor += chunk * rows;

                // Gather slice.
                let gspans = [(4096u64, 211usize), (9001, 333)];
                reads.push(ScatterRead {
                    fp: Arc::clone(&fps[s]),
                    layout: SliceLayout::gather(0, gspans),
                    dst_offset: cursor,
                    len: 544,
                });
                for (o, l) in gspans {
                    expected.extend_from_slice(&shard_data[s][o as usize..o as usize + l]);
                }
                cursor += 544;
            }

            let mut out = vec![0xEEu8; cursor];
            reader.read_scatter_into(&mut out, &reads).unwrap();
            assert_eq!(out, expected);
            assert!(reader.handles.lock().by_path.len() <= MAX_CACHED_HANDLES);
        }
    }

    #[cfg_attr(miri, ignore = "requires OS O_NONBLOCK/O_DIRECT file syscalls")]
    #[test]
    fn read_scatter_into_rejects_overlap_oob_and_mutated_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("check.bin");
        File::create(&p)
            .unwrap()
            .write_all(&vec![0x5Au8; 8192])
            .unwrap();
        let fp = Arc::new(FileFingerprint::from_path(&p).unwrap());
        let reader = DirectFileReader::new(true);

        // Overlapping destination ranges must fail before reading.
        let mut dst = vec![0u8; 256];
        let err = reader
            .read_scatter_into(
                &mut dst,
                &[
                    ScatterRead {
                        fp: Arc::clone(&fp),
                        layout: SliceLayout::Contiguous { offset: 0 },
                        dst_offset: 0,
                        len: 64,
                    },
                    ScatterRead {
                        fp: Arc::clone(&fp),
                        layout: SliceLayout::Contiguous { offset: 64 },
                        dst_offset: 32,
                        len: 64,
                    },
                ],
            )
            .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));

        // Out-of-bounds destination offset + overflow.
        let err = reader
            .read_scatter_into(
                &mut dst,
                &[ScatterRead {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 0 },
                    dst_offset: 200,
                    len: 64,
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));
        let err = reader
            .read_scatter_into(
                &mut dst,
                &[ScatterRead {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 0 },
                    dst_offset: usize::MAX,
                    len: 4,
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LoaderError::InvalidArgument(_)));

        // Out-of-bounds file offset -> CheckpointError.
        let err = reader
            .read_scatter_into(
                &mut dst,
                &[ScatterRead {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 8150 },
                    dst_offset: 0,
                    len: 64,
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LoaderError::Checkpoint(_)));

        // Mutated file detected even after an earlier read cached the handle.
        reader
            .read_scatter_into(
                &mut dst,
                &[ScatterRead {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 0 },
                    dst_offset: 0,
                    len: 64,
                }],
            )
            .unwrap();
        assert_eq!(&dst[..64], &[0x5Au8; 64]);
        let f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.set_len(1024).unwrap();
        drop(f);

        let err = reader
            .read_scatter_into(
                &mut dst,
                &[ScatterRead {
                    fp: Arc::clone(&fp),
                    layout: SliceLayout::Contiguous { offset: 0 },
                    dst_offset: 0,
                    len: 64,
                }],
            )
            .unwrap_err();
        assert!(matches!(err, LoaderError::Checkpoint(_)));
    }
}
