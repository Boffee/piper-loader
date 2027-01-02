mod index;
mod layout;
mod slice;

#[cfg(test)]
mod tests;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::error::{LoaderError, Result};

pub use index::SafetensorsIndex;
pub use layout::{FileSegment, SliceLayout};
pub use slice::{FileTensor, FileTensorIdentity};

/// Tensor element data types supported by `.safetensors`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F8E4M3,
    F8E5M2,
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    /// Parse a `.safetensors` dtype string (e.g. `"BF16"`, `"F8_E4M3"`).
    pub fn parse_safetensors(s: &str) -> Result<Self> {
        match s {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F32" => Ok(Self::F32),
            "F64" => Ok(Self::F64),
            other => Err(LoaderError::Checkpoint(format!(
                "unsupported safetensors dtype: {other:?}"
            ))),
        }
    }

    /// Size of one element in bytes.
    #[must_use]
    pub const fn element_bytes(&self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Canonical PyTorch dtype attribute name (e.g. `"bfloat16"`, `"float8_e4m3fn"`).
    #[must_use]
    pub const fn to_torch_name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::U8 => "uint8",
            Self::I8 => "int8",
            Self::U16 => "uint16",
            Self::I16 => "int16",
            Self::U32 => "uint32",
            Self::I32 => "int32",
            Self::U64 => "uint64",
            Self::I64 => "int64",
            Self::F8E4M3 => "float8_e4m3fn",
            Self::F8E5M2 => "float8_e5m2",
            Self::F16 => "float16",
            Self::BF16 => "bfloat16",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }
}

/// Immutable OS file fingerprint used to detect checkpoint replacement or truncation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub modified_nanoseconds: i128,
    pub identity_high: u64,
    pub identity_low: u64,
}

/// Open `path` read-only without blocking on Unix FIFOs and verify via `fstat`
/// that it refers to a regular file.
pub(crate) fn open_regular_file(path: &Path) -> Result<File> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = File::open(path)?;

    if !file.metadata()?.is_file() {
        return Err(LoaderError::Checkpoint(format!(
            "checkpoint path is not a regular file: {}",
            path.display()
        )));
    }
    Ok(file)
}

impl FileFingerprint {
    /// Capture file metadata and OS identity for `path`.
    #[cfg(test)]
    pub(crate) fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = open_regular_file(path_ref)?;
        Self::from_open_file(path_ref.to_path_buf(), &file)
    }

    /// Capture file metadata and OS identity from an already-open file handle.
    pub fn from_open_file(path: PathBuf, file: &File) -> Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(LoaderError::Checkpoint(format!(
                "checkpoint path is not a regular file: {}",
                path.display()
            )));
        }
        let modified_nanoseconds = metadata
            .modified()
            .ok()
            .and_then(|timestamp| timestamp.duration_since(UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos() as i128)
            .unwrap_or(0);
        let (identity_high, identity_low) = read_os_file_identity(file, &metadata)?;
        Ok(Self {
            path,
            size_bytes: metadata.len(),
            modified_nanoseconds,
            identity_high,
            identity_low,
        })
    }

    /// Verify that an open file still matches this fingerprint.
    pub fn validate_open_file(&self, file: &File) -> Result<()> {
        let current = Self::from_open_file(self.path.clone(), file)?;
        if current.size_bytes != self.size_bytes
            || current.modified_nanoseconds != self.modified_nanoseconds
            || current.identity_high != self.identity_high
            || current.identity_low != self.identity_low
        {
            return Err(LoaderError::Checkpoint(format!(
                "checkpoint file changed on disk: {}",
                self.path.display()
            )));
        }
        Ok(())
    }
}

#[cfg(unix)]
fn read_os_file_identity(_file: &File, metadata: &std::fs::Metadata) -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(windows)]
fn read_os_file_identity(file: &File, _metadata: &std::fs::Metadata) -> Result<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    // SAFETY: `BY_HANDLE_FILE_INFORMATION` is a plain Win32 POD struct initialized by the OS call.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `file` is a valid open Windows file handle and `&mut info` is valid writable storage.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle() as _, &mut info) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let file_index = ((info.nFileIndexHigh as u64) << 32) | (info.nFileIndexLow as u64);
    Ok((info.dwVolumeSerialNumber as u64, file_index))
}
