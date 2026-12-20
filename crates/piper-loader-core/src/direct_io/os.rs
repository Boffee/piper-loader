use std::fs::File;

use crate::error::{LoaderError, Result};
use crate::safetensors::open_regular_file;

pub(crate) const DIRECT_ALIGNMENT: usize = 4096;
pub(crate) const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;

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
