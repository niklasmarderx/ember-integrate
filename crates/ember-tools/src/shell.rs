//! Shell tool.

use crate::{registry::{ToolDefinition, ToolHandler, ToolOutput}, Error, Result};
use async_trait::async_trait;
use serde_json::Value;
use tokio::process::Command;

pub struct ShellTool {
    enabled: bool,
}

impl ShellTool {
    pub fn new() -> Self { Self { enabled: true } }
}

impl Default for ShellTool {
    fn default() -> Self { Self::new() }
}

#[async_trait]
impl ToolHandler for ShellTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new("shell", "Execute shell commands")
            .add_string_param("command", "The shell command to execute", true)
    }

    async fn execute(&self, arguments: Value) -> Result<ToolOutput> {
        let cmd = arguments.get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::invalid_arguments("shell", "Missing 'command'"))?;

        let output = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .output()
            .await
            .map_err(|e| Error::execution_failed("shell", e.to_string()))?;

        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let combined = if stderr.is_empty() { stdout } else { format!("{}\n{}", stdout, stderr) };

        Ok(if output.status.success() {
            ToolOutput::success(combined)
        } else {
            ToolOutput::failure(combined)
        })
    }

    fn is_enabled(&self) -> bool { self.enabled }
}
