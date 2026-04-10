//! # Ember Tools — built-in tools for Ember AI agents.

mod error;
mod registry;

#[cfg(feature = "shell")]
pub mod shell;

#[cfg(feature = "filesystem")]
pub mod filesystem;

#[cfg(feature = "web")]
pub mod web;

#[cfg(feature = "git")]
pub mod git;

pub use error::{Error, Result};
pub use registry::{ToolDefinition, ToolHandler, ToolOutput, ToolRegistry};

#[cfg(feature = "shell")]
pub use shell::ShellTool;

#[cfg(feature = "filesystem")]
pub use filesystem::FilesystemTool;

#[cfg(feature = "web")]
pub use web::WebTool;

#[cfg(feature = "git")]
pub use git::GitTool;
