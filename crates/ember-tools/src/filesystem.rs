//! Filesystem tool.

use crate::{registry::{ToolDefinition, ToolHandler, ToolOutput}, Error, Result};
use async_trait::async_trait;
use serde_json::Value;

pub struct FilesystemTool {
    enabled: bool,
}

impl FilesystemTool {
    pub fn new() -> Self { Self { enabled: true } }
}

impl Default for FilesystemTool {
    fn default() -> Self { Self::new() }
}

#[async_trait]
impl ToolHandler for FilesystemTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new("filesystem", "Read and write files")
            .add_string_param("operation", "Operation: read, write, list", true)
            .add_string_param("path", "File or directory path", true)
            .add_string_param("content", "Content to write (for write operation)", false)
    }

    async fn execute(&self, arguments: Value) -> Result<ToolOutput> {
        let op = arguments.get("operation").and_then(|v| v.as_str())
            .ok_or_else(|| Error::invalid_arguments("filesystem", "Missing 'operation'"))?;
        let path = arguments.get("path").and_then(|v| v.as_str())
            .ok_or_else(|| Error::invalid_arguments("filesystem", "Missing 'path'"))?;

        match op {
            "read" => {
                let content = tokio::fs::read_to_string(path).await
                    .map_err(|e| Error::execution_failed("filesystem", e.to_string()))?;
                Ok(ToolOutput::success(content))
            }
            "write" => {
                let content = arguments.get("content").and_then(|v| v.as_str()).unwrap_or("");
                tokio::fs::write(path, content).await
                    .map_err(|e| Error::execution_failed("filesystem", e.to_string()))?;
                Ok(ToolOutput::success(format!("Written to {}", path)))
            }
            "list" => {
                let mut entries = tokio::fs::read_dir(path).await
                    .map_err(|e| Error::execution_failed("filesystem", e.to_string()))?;
                let mut names = vec![];
                while let Ok(Some(entry)) = entries.next_entry().await {
                    names.push(entry.file_name().to_string_lossy().to_string());
                }
                Ok(ToolOutput::success(names.join("\n")))
            }
            _ => Err(Error::invalid_arguments("filesystem", format!("Unknown op: {}", op))),
        }
    }

    fn is_enabled(&self) -> bool { self.enabled }
}
