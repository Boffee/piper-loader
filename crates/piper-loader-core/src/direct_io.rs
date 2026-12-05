use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::host_memory::{AlignedRegion, align_up};
use crate::safetensors::{FileFingerprint, SliceLayout, open_regular_file};

const DIRECT_ALIGNMENT: usize = 4096;
const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;
const MAX_WINDOW_BYTES: usize = 4 * 1024 * 1024;
const MAX_GAP_BYTES: u64 = 256 * 1024;
const MAX_CACHED_HANDLES: usize = 32;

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
pub struct DirectFileReader {
    enable_direct: bool,
    handles: Mutex<HandlePool>,
}

impl Default for DirectFileReader {
    fn default() -> Self {
        Self::new(true)
    }
}

impl DirectFileReader {
    #[must_use]
    pub fn new(enable_direct: bool) -> Self {
        Self {
            enable_direct,
            handles: Mutex::new(HandlePool {
                by_path: HashMap::new(),
                lru: VecDeque::new(),
            }),
        }
    }

    /// Clear all cached OS file descriptors.
    pub fn clear_handles(&self) {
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
    pub fn read_exact_at(&self, fp: &FileFingerprint, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            LoaderError::InvalidArgument("read offset + length overflowed".into())
        })?;
        if end > fp.len {
            return Err(LoaderError::Checkpoint(format!(
                "read range [{offset}, {end}) exceeds file length {}",
                fp.len
            )));
        }

        let mut handle = self.get_or_open(fp)?;
        let mut stage = None;
        self.read_exact_with_handle(fp, &mut handle, &mut stage, offset, dst)
    }

    /// Read a contiguous, 2-D strided, or gathered byte layout into `dst`.
    ///
    /// Non-contiguous spans are coalesced into `<= 4 MiB` sequential windows
    /// (`MAX_GAP_BYTES = 256 KiB`) using one reused 4 KiB-aligned staging buffer
    /// so column slicing never issues per-row `O_DIRECT` syscalls.
    pub fn read_layout(
        &self,
        fp: &FileFingerprint,
        layout: &SliceLayout,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_layout_inner(fp, layout, 0, dst, true)
    }

    /// Read logical byte range `[start_byte, start_byte + dst.len())` of `layout`
    /// into `dst`, enabling incremental bounce-slot streaming without allocating a
    /// full-weight staging buffer.
    pub fn read_layout_range(
        &self,
        fp: &FileFingerprint,
        layout: &SliceLayout,
        start_byte: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.read_layout_inner(fp, layout, start_byte, dst, false)
    }

    fn read_layout_inner(
        &self,
        fp: &FileFingerprint,
        layout: &SliceLayout,
        start_byte: usize,
        dst: &mut [u8],
        require_full: bool,
    ) -> Result<()> {
        let end_byte = start_byte.checked_add(dst.len()).ok_or_else(|| {
            LoaderError::InvalidArgument("layout read range start + len overflowed".into())
        })?;
        match layout {
            SliceLayout::Contiguous { offset } => {
                let off = offset.checked_add(start_byte as u64).ok_or_else(|| {
                    LoaderError::InvalidArgument("contiguous layout offset overflowed".into())
                })?;
                self.read_exact_at(fp, off, dst)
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
                if (require_full && dst.len() != total) || end_byte > total {
                    return Err(LoaderError::InvalidArgument(format!(
                        "strided layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                    )));
                }
                if dst.is_empty() {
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
                let (mut rem, mut chunk_idx, mut in_chunk) = (
                    dst.len(),
                    start_byte / *chunk_bytes,
                    start_byte % *chunk_bytes,
                );
                let spans = std::iter::from_fn(move || {
                    if rem == 0 {
                        return None;
                    }
                    let take = (*chunk_bytes - in_chunk).min(rem);
                    let off = *offset + (chunk_idx as u64) * *stride_bytes + in_chunk as u64;
                    rem -= take;
                    chunk_idx += 1;
                    in_chunk = 0;
                    Some((off, take))
                });
                self.read_spans_windowed(fp, spans, dst)
            }
            SliceLayout::Gather { spans } => {
                let mut total = 0usize;
                for &(off, len) in spans.iter() {
                    total = total.checked_add(len).ok_or_else(|| {
                        LoaderError::InvalidArgument("gather layout byte size overflowed".into())
                    })?;
                    let end = off.checked_add(len as u64).ok_or_else(|| {
                        LoaderError::InvalidArgument("gather span offset overflowed".into())
                    })?;
                    if end > fp.len {
                        return Err(LoaderError::Checkpoint(format!(
                            "gather read range [{off}, {end}) exceeds file length {}",
                            fp.len
                        )));
                    }
                }
                if (require_full && dst.len() != total) || end_byte > total {
                    return Err(LoaderError::InvalidArgument(format!(
                        "gather layout range [{start_byte}, {end_byte}) incompatible with size {total}"
                    )));
                }
                if dst.is_empty() {
                    return Ok(());
                }
                let mut pos = 0usize;
                let mut sub_spans = Vec::new();
                for &(off, len) in spans.iter() {
                    let sp_end = pos + len;
                    if sp_end > start_byte && pos < end_byte {
                        let lo = start_byte.max(pos);
                        let hi = end_byte.min(sp_end);
                        sub_spans.push((off + (lo - pos) as u64, hi - lo));
                    }
                    pos = sp_end;
                    if pos >= end_byte {
                        break;
                    }
                }
                self.read_spans_windowed(fp, sub_spans, dst)
            }
        }
    }

    fn read_exact_with_handle(
        &self,
        fp: &FileFingerprint,
        handle: &mut Arc<CachedHandle>,
        stage: &mut Option<AlignedRegion>,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        if !handle.direct {
            return pread_exact(&handle.file, offset, dst);
        }

        // Fast path: offset, destination pointer, and length are all 4 KiB-aligned.
        let mask = DIRECT_ALIGNMENT - 1;
        if ((dst.as_ptr() as usize) & mask) == 0
            && (offset & (DIRECT_ALIGNMENT_U64 - 1)) == 0
            && (dst.len() & mask) == 0
        {
            if pread_exact(&handle.file, offset, dst).is_ok() {
                return Ok(());
            }
            *handle = self.open_buffered_fallback(fp)?;
            return pread_exact(&handle.file, offset, dst);
        }

        // Unaligned direct read: stage in <= MAX_WINDOW_BYTES chunks via reused AlignedRegion.
        let mut cur_off = offset;
        for chunk in dst.chunks_mut(MAX_WINDOW_BYTES) {
            let bytes = self.read_window_into_stage(fp, handle, stage, cur_off, chunk.len())?;
            chunk.copy_from_slice(bytes);
            cur_off += chunk.len() as u64;
        }
        Ok(())
    }

    /// Read `[offset, offset + len)` (`len <= MAX_WINDOW_BYTES`) into `stage` using
    /// 4 KiB-aligned Direct I/O with automatic buffered fallback, returning `&stage[..len]`.
    fn read_window_into_stage<'a>(
        &self,
        fp: &FileFingerprint,
        handle: &mut Arc<CachedHandle>,
        stage: &'a mut Option<AlignedRegion>,
        offset: u64,
        len: usize,
    ) -> Result<&'a [u8]> {
        let max_stage = align_up(MAX_WINDOW_BYTES + 2 * DIRECT_ALIGNMENT, DIRECT_ALIGNMENT);
        let needed = align_up(len + 2 * DIRECT_ALIGNMENT, DIRECT_ALIGNMENT);
        if stage.as_ref().is_none_or(|s| s.len() < needed) {
            let cap = align_up(
                needed.next_power_of_two().min(max_stage).max(needed),
                DIRECT_ALIGNMENT,
            );
            *stage = Some(AlignedRegion::allocate(cap)?);
        }
        let region = stage.as_mut().expect("stage allocated");

        let mut head_skip = None;
        if handle.direct {
            let aligned_start = align_down_u64(offset, DIRECT_ALIGNMENT_U64);
            let skip = (offset - aligned_start) as usize;
            let aligned_len = align_up(skip + len, DIRECT_ALIGNMENT);
            debug_assert!(aligned_len <= region.len());
            // SAFETY: `region` is an exclusively owned `AlignedRegion` with `len() >= aligned_len`.
            let stage_slice =
                unsafe { std::slice::from_raw_parts_mut(region.as_mut_ptr(), aligned_len) };
            if let Ok(got) = pread_direct_some(&handle.file, fp.len, aligned_start, stage_slice) {
                let valid_limit =
                    usize::try_from(fp.len.saturating_sub(aligned_start)).unwrap_or(usize::MAX);
                if got.min(valid_limit) >= skip + len {
                    head_skip = Some(skip);
                }
            }
            if head_skip.is_none() {
                *handle = self.open_buffered_fallback(fp)?;
            }
        }
        let skip = match head_skip {
            Some(s) => s,
            None => {
                // SAFETY: `region` is exclusively owned with `len() >= len`.
                let buf = unsafe { std::slice::from_raw_parts_mut(region.as_mut_ptr(), len) };
                pread_exact(&handle.file, offset, buf)?;
                0
            }
        };
        // SAFETY: `skip + len <= region.len()` and bytes `[skip..skip + len]` were populated above.
        Ok(unsafe { std::slice::from_raw_parts(region.as_ptr().add(skip), len) })
    }

    fn read_spans_windowed<I>(&self, fp: &FileFingerprint, spans: I, dst: &mut [u8]) -> Result<()>
    where
        I: IntoIterator<Item = (u64, usize)>,
    {
        let mut handle = self.get_or_open(fp)?;
        let mut stage: Option<AlignedRegion> = None;
        let mut window: Vec<(u64, usize, usize)> = Vec::new();
        let (mut win_start, mut win_end, mut dst_pos) = (0u64, 0u64, 0usize);

        let flush = |handle: &mut Arc<CachedHandle>,
                     stage: &mut Option<AlignedRegion>,
                     window: &mut Vec<(u64, usize, usize)>,
                     win_start: u64,
                     win_end: u64,
                     dst: &mut [u8]|
         -> Result<()> {
            if window.is_empty() {
                return Ok(());
            }
            if window.len() == 1 {
                let (off, dpos, len) = window[0];
                window.clear();
                return self.read_exact_with_handle(
                    fp,
                    handle,
                    stage,
                    off,
                    &mut dst[dpos..dpos + len],
                );
            }
            let win_bytes = self.read_window_into_stage(
                fp,
                handle,
                stage,
                win_start,
                (win_end - win_start) as usize,
            )?;
            for &(off, dpos, len) in window.iter() {
                let rel = (off - win_start) as usize;
                dst[dpos..dpos + len].copy_from_slice(&win_bytes[rel..rel + len]);
            }
            window.clear();
            Ok(())
        };

        for (off, len) in spans {
            if len == 0 {
                continue;
            }
            let cur_dst = dst_pos;
            dst_pos += len;
            if len > MAX_WINDOW_BYTES {
                flush(
                    &mut handle,
                    &mut stage,
                    &mut window,
                    win_start,
                    win_end,
                    dst,
                )?;
                self.read_exact_with_handle(
                    fp,
                    &mut handle,
                    &mut stage,
                    off,
                    &mut dst[cur_dst..cur_dst + len],
                )?;
                continue;
            }
            let end = off + len as u64;
            if !window.is_empty() && !can_coalesce_span(win_start, win_end, off, end) {
                flush(
                    &mut handle,
                    &mut stage,
                    &mut window,
                    win_start,
                    win_end,
                    dst,
                )?;
            }
            if window.is_empty() {
                win_start = off;
                win_end = end;
            } else {
                win_end = win_end.max(end);
            }
            window.push((off, cur_dst, len));
        }

        flush(
            &mut handle,
            &mut stage,
            &mut window,
            win_start,
            win_end,
            dst,
        )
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
        && end.max(win_end) - win_start <= MAX_WINDOW_BYTES as u64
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
        let slice = unsafe { std::slice::from_raw_parts_mut(aligned.as_mut_ptr(), 8192) };
        reader.read_exact_at(&fp, 4096, slice).unwrap();
        assert_eq!(slice, &data[4096..12288]);
    }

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

            // Gather with variable lengths, large gap (> 256 KiB), non-monotonic span,
            // and one oversized span (> 4 MiB).
            let spans: Vec<(u64, usize)> = vec![
                (19, 100),
                (500, 333),
                (400_000, 777), // > 256 KiB gap -> new window
                (120, 50),      // non-monotonic -> new window
                (512, MAX_WINDOW_BYTES + 1024),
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
        // 1000 rows × stride 4096 (~4.09 MB < 4 MiB) -> 1 coalesced window!
        assert_eq!(count_windows(1000), 1);
        // 1500 rows × stride 4096 (~6.14 MB) -> 2 coalesced windows (not 1500)!
        assert_eq!(count_windows(1500), 2);
    }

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
}
