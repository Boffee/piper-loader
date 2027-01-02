use std::fs::File;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;

use crate::error::{LoaderError, Result};
use crate::safetensors::{FileFingerprint, open_regular_file};

pub(crate) const DIRECT_ALIGNMENT: usize = 4096;
pub(crate) const DIRECT_ALIGNMENT_U64: u64 = DIRECT_ALIGNMENT as u64;

/// One opened shard file with lazy buffered fallback if `O_DIRECT` /
/// `FILE_FLAG_NO_BUFFERING` fails at runtime.
pub(crate) struct OpenedShardFile {
    fingerprint: FileFingerprint,
    primary: File,
    primary_is_direct: AtomicBool,
    fallback: OnceLock<File>,
    fallback_lock: Mutex<()>,
    random_access: bool,
}

impl OpenedShardFile {
    pub(crate) fn open(
        fingerprint: FileFingerprint,
        direct_io: bool,
        random_access: bool,
    ) -> Result<Self> {
        let (file, is_direct) = open_file_maybe_direct(&fingerprint.path, direct_io)?;
        fingerprint.validate_open_file(&file)?;
        if !is_direct && random_access {
            advise_random(&file);
        }
        Ok(Self {
            fingerprint,
            primary: file,
            primary_is_direct: AtomicBool::new(is_direct),
            fallback: OnceLock::new(),
            fallback_lock: Mutex::new(()),
            random_access,
        })
    }

    #[inline]
    pub(crate) fn fingerprint(&self) -> &FileFingerprint {
        &self.fingerprint
    }

    #[inline]
    pub(crate) fn is_direct(&self) -> bool {
        self.primary_is_direct.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn direct_file(&self) -> Option<&File> {
        self.is_direct().then_some(&self.primary)
    }

    #[inline]
    pub(crate) fn buffered_file(&self) -> &File {
        self.fallback.get().unwrap_or(&self.primary)
    }

    #[inline]
    pub(crate) fn validate(&self, expected: &FileFingerprint) -> Result<()> {
        expected.validate_open_file(&self.primary)
    }

    #[cfg(target_os = "linux")]
    #[inline]
    pub(crate) fn primary_raw_fd(&self) -> i32 {
        use std::os::unix::io::AsRawFd;
        self.primary.as_raw_fd()
    }

    pub(crate) fn get_or_open_buffered_fallback(&self) -> Result<&File> {
        if let Some(file) = self.fallback.get() {
            return Ok(file);
        }
        let _guard = self.fallback_lock.lock();
        if let Some(file) = self.fallback.get() {
            return Ok(file);
        }
        let (file, _) = open_file_maybe_direct(&self.fingerprint.path, false)?;
        self.fingerprint.validate_open_file(&file)?;
        if self.random_access {
            advise_random(&file);
        }
        let _ = self.fallback.set(file);
        self.primary_is_direct.store(false, Ordering::Release);
        Ok(self.fallback.get().expect("fallback populated above"))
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
fn read_positional_once(file: &File, offset: u64, destination: &mut [u8]) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    loop {
        match file.read_at(destination, offset) {
            Ok(bytes_read) => return Ok(bytes_read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
}

#[cfg(windows)]
fn read_positional_once(file: &File, offset: u64, destination: &mut [u8]) -> Result<usize> {
    use std::os::windows::fs::FileExt;
    loop {
        match file.seek_read(destination, offset) {
            Ok(bytes_read) => return Ok(bytes_read),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
}

fn read_positional_some(file: &File, offset: u64, destination: &mut [u8]) -> Result<usize> {
    let mut total = 0usize;
    while total < destination.len() {
        let bytes_read =
            read_positional_once(file, offset + total as u64, &mut destination[total..])?;
        if bytes_read == 0 {
            break;
        }
        total += bytes_read;
    }
    Ok(total)
}

/// Positional read loop safe for `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` where
/// reading past an unaligned EOF returns a short unaligned tail (`< destination.len()`).
/// Issuing a second read at that unaligned offset/pointer would fail with
/// `EINVAL` / `ERROR_INVALID_PARAMETER`, so stop at EOF or any unaligned boundary.
pub(crate) fn read_direct_some(
    file: &File,
    file_bytes: u64,
    offset: u64,
    destination: &mut [u8],
) -> Result<usize> {
    let mut total = 0usize;
    while total < destination.len() {
        let bytes_read =
            read_positional_once(file, offset + total as u64, &mut destination[total..])?;
        if bytes_read == 0 {
            break;
        }
        total += bytes_read;
        if offset.saturating_add(total as u64) >= file_bytes
            || (total & (DIRECT_ALIGNMENT - 1)) != 0
        {
            break;
        }
    }
    Ok(total)
}

pub(crate) fn read_positional_exact(
    file: &File,
    offset: u64,
    destination: &mut [u8],
) -> Result<()> {
    let bytes_read = read_positional_some(file, offset, destination)?;
    if bytes_read != destination.len() {
        return Err(LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "short positional read: got {bytes_read}, expected {}",
                destination.len()
            ),
        )));
    }
    Ok(())
}
