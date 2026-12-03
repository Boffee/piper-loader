use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::host_memory::{AlignedRegion, align_down, align_up};
use crate::safetensors::FileFingerprint;

const DIRECT_ALIGNMENT: usize = 4096;
const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;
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
        {
            let mut pool = self.handles.lock();
            if let Some(existing) = pool.by_path.get(&fp.path)
                && &existing.fp == fp
            {
                let h = existing.clone();
                if let Some(pos) = pool.lru.iter().position(|p| p == &fp.path) {
                    pool.lru.remove(pos);
                }
                pool.lru.push_back(fp.path.clone());
                return Ok(h);
            }
        }

        let (file, direct) = open_file_maybe_direct(&fp.path, self.enable_direct)?;
        fp.verify_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fp: fp.clone(),
            file,
            direct,
        });

        let mut pool = self.handles.lock();
        if let Some(pos) = pool.lru.iter().position(|p| p == &fp.path) {
            pool.lru.remove(pos);
        }
        pool.by_path.insert(fp.path.clone(), handle.clone());
        pool.lru.push_back(fp.path.clone());
        while pool.lru.len() > MAX_CACHED_HANDLES {
            if let Some(old) = pool.lru.pop_front() {
                pool.by_path.remove(&old);
            }
        }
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

        let handle = self.get_or_open(fp)?;
        if !handle.direct {
            return pread_exact(&handle.file, offset, dst);
        }

        // Fast path: offset, destination pointer, and length are all 4 KiB-aligned.
        let mask = DIRECT_ALIGNMENT - 1;
        let dst_aligned = ((dst.as_ptr() as usize) & mask) == 0;
        let off_aligned = ((offset as usize) & mask) == 0;
        let len_aligned = (dst.len() & mask) == 0;
        if dst_aligned && off_aligned && len_aligned {
            match pread_exact(&handle.file, offset, dst) {
                Ok(()) => return Ok(()),
                Err(_) => {
                    // Fallback cleanly to buffered handle on filesystems rejecting direct read.
                    return self.read_buffered_fallback(fp, offset, dst);
                }
            }
        }

        // Unaligned direct read: stage through a 4 KiB-aligned region in <=4 MiB chunks.
        match read_direct_staged(&handle.file, fp.len, offset, dst) {
            Ok(()) => Ok(()),
            Err(_) => self.read_buffered_fallback(fp, offset, dst),
        }
    }

    fn read_buffered_fallback(
        &self,
        fp: &FileFingerprint,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        let file = File::open(&fp.path)?;
        fp.verify_open_file(&file)?;
        let handle = Arc::new(CachedHandle {
            fp: fp.clone(),
            file,
            direct: false,
        });
        {
            let mut pool = self.handles.lock();
            pool.by_path.insert(fp.path.clone(), handle.clone());
        }
        pread_exact(&handle.file, offset, dst)
    }
}

fn read_direct_staged(file: &File, file_len: u64, offset: u64, dst: &mut [u8]) -> Result<()> {
    let mut remaining = dst.len();
    let mut dst_pos = 0usize;
    let mut cur_off = offset;
    let buf_size = align_up(
        remaining.min(MAX_CHUNK_BYTES) + 2 * DIRECT_ALIGNMENT,
        DIRECT_ALIGNMENT,
    );
    let mut stage = AlignedRegion::allocate(buf_size)?;

    while remaining > 0 {
        let aligned_start = align_down(cur_off as usize, DIRECT_ALIGNMENT) as u64;
        let head_skip = (cur_off - aligned_start) as usize;
        let max_payload = (stage.len() - head_skip).min(remaining);
        let raw_need = head_skip + max_payload;
        let aligned_read_len = align_up(raw_need, DIRECT_ALIGNMENT).min(stage.len());

        let stage_slice =
            unsafe { std::slice::from_raw_parts_mut(stage.as_mut_ptr(), aligned_read_len) };
        let got = pread_some(file, aligned_start, stage_slice)?;
        let valid_limit = (file_len.saturating_sub(aligned_start)) as usize;
        let usable = got.min(valid_limit);
        if usable < head_skip + max_payload {
            return Err(LoaderError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short direct read",
            )));
        }
        dst[dst_pos..dst_pos + max_payload]
            .copy_from_slice(&stage_slice[head_skip..head_skip + max_payload]);
        dst_pos += max_payload;
        cur_off += max_payload as u64;
        remaining -= max_payload;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn open_file_maybe_direct(path: &std::path::Path, enable_direct: bool) -> Result<(File, bool)> {
    use std::os::unix::fs::OpenOptionsExt;
    if enable_direct
        && let Ok(f) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
    {
        return Ok((f, true));
    }
    Ok((File::open(path)?, false))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn open_file_maybe_direct(path: &std::path::Path, _enable_direct: bool) -> Result<(File, bool)> {
    Ok((File::open(path)?, false))
}

#[cfg(windows)]
fn open_file_maybe_direct(path: &std::path::Path, enable_direct: bool) -> Result<(File, bool)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
    if enable_direct
        && let Ok(f) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
    {
        return Ok((f, true));
    }
    Ok((File::open(path)?, false))
}

#[cfg(unix)]
fn pread_some(file: &File, offset: u64, dst: &mut [u8]) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut total = 0usize;
    while total < dst.len() {
        let n = file.read_at(&mut dst[total..], offset + total as u64)?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

#[cfg(windows)]
fn pread_some(file: &File, offset: u64, dst: &mut [u8]) -> Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut total = 0usize;
    while total < dst.len() {
        let n = file.seek_read(&mut dst[total..], offset + total as u64)?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

fn pread_exact(file: &File, offset: u64, dst: &mut [u8]) -> Result<()> {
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
}
