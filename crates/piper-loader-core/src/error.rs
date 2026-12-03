use thiserror::Error;

/// Unified error type across the `piper-loader` Rust core.
#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("checkpoint error: {0}")]
    Checkpoint(String),

    #[error("GPU runtime error: {0}")]
    Gpu(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("invalid state: {0}")]
    State(String),

    #[error("capacity exhausted: {0}")]
    Capacity(String),
}

pub type Result<T> = std::result::Result<T, LoaderError>;
