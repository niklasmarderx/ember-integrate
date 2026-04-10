//! LLM error types.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("API error ({provider}): [{status}] {message}")]
    ApiError {
        status: u16,
        message: String,
        provider: String,
    },
    #[error("Config error: {0}")]
    ConfigError(String),
    #[error("Network error: {0}")]
    NetworkError(String),
    #[error("Serialization error: {0}")]
    SerializationError(String),
    #[error("Stream error: {0}")]
    StreamError(String),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    RateLimit,
    ServerError,
    AuthError,
    NotFound,
    Unknown,
}
