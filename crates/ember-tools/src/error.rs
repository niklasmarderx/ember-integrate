//! Tool error types.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("Execution failed ({tool}): {message}")]
    ExecutionFailed { tool: String, message: String },
    #[error("Invalid arguments ({tool}): {message}")]
    InvalidArguments { tool: String, message: String },
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

impl Error {
    pub fn execution_failed(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Self::ExecutionFailed { tool: tool.into(), message: message.into() }
    }
    pub fn invalid_arguments(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Self::InvalidArguments { tool: tool.into(), message: message.into() }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
