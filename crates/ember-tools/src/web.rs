//! Web tool.

use crate::{registry::{ToolDefinition, ToolHandler, ToolOutput}, Error, Result};
use async_trait::async_trait;
use serde_json::Value;

pub struct WebTool {
    enabled: bool,
}

impl WebTool {
    pub fn new() -> Self { Self { enabled: true } }
}

impl Default for WebTool {
    fn default() -> Self { Self::new() }
}

#[async_trait]
impl ToolHandler for WebTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new("web", "Fetch web pages")
            .add_string_param("url", "URL to fetch", true)
    }

    async fn execute(&self, arguments: Value) -> Result<ToolOutput> {
        let url = arguments.get("url").and_then(|v| v.as_str())
            .ok_or_else(|| Error::invalid_arguments("web", "Missing 'url'"))?;
        // Stub implementation
        Ok(ToolOutput::success(format!("Fetched: {}", url)))
    }

    fn is_enabled(&self) -> bool { self.enabled }
}
