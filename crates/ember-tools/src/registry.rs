//! Tool registry.

use crate::{Error, Result};
use async_trait::async_trait;
use ember_llm::{LLMToolDefinition, ToolCall};
use serde_json::Value;

/// Output from a tool execution.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub output: String,
    pub success: bool,
}

impl ToolOutput {
    pub fn success(output: impl Into<String>) -> Self {
        Self { output: output.into(), success: true }
    }
    pub fn failure(output: impl Into<String>) -> Self {
        Self { output: output.into(), success: false }
    }
}

/// Minimal parameter definition for tool schema.
#[derive(Debug, Clone)]
pub struct ParamDef {
    pub name: String,
    pub description: String,
    pub required: bool,
    pub param_type: String,
}

/// Tool definition exposed to LLMs.
#[derive(Debug, Clone)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub params: Vec<ParamDef>,
}

impl ToolDefinition {
    pub fn new(name: &str, description: &str) -> Self {
        Self { name: name.to_owned(), description: description.to_owned(), params: vec![] }
    }

    pub fn add_string_param(mut self, name: &str, description: &str, required: bool) -> Self {
        self.params.push(ParamDef {
            name: name.to_owned(),
            description: description.to_owned(),
            required,
            param_type: "string".to_owned(),
        });
        self
    }

    pub fn add_boolean_param(mut self, name: &str, description: &str, required: bool) -> Self {
        self.params.push(ParamDef {
            name: name.to_owned(),
            description: description.to_owned(),
            required,
            param_type: "boolean".to_owned(),
        });
        self
    }

    pub fn add_integer_param(mut self, name: &str, description: &str, required: bool) -> Self {
        self.params.push(ParamDef {
            name: name.to_owned(),
            description: description.to_owned(),
            required,
            param_type: "integer".to_owned(),
        });
        self
    }

    pub fn to_llm_definition(&self) -> LLMToolDefinition {
        let mut properties = serde_json::Map::new();
        let mut required_fields = vec![];

        for p in &self.params {
            let schema = serde_json::json!({
                "type": p.param_type,
                "description": p.description
            });
            properties.insert(p.name.clone(), schema);
            if p.required {
                required_fields.push(p.name.clone());
            }
        }

        LLMToolDefinition {
            name: self.name.clone(),
            description: self.description.clone(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": properties,
                "required": required_fields
            }),
        }
    }
}

#[async_trait]
pub trait ToolHandler: Send + Sync {
    fn definition(&self) -> ToolDefinition;
    async fn execute(&self, arguments: Value) -> Result<ToolOutput>;
    fn is_enabled(&self) -> bool { true }
}

/// Registry of available tools.
pub struct ToolRegistry {
    tools: Vec<Box<dyn ToolHandler>>,
}

impl ToolRegistry {
    pub fn new() -> Self { Self { tools: vec![] } }

    pub fn register<T: ToolHandler + 'static>(&mut self, tool: T) {
        self.tools.push(Box::new(tool));
    }

    pub fn is_empty(&self) -> bool { self.tools.is_empty() }

    pub fn len(&self) -> usize { self.tools.len() }

    pub fn tool_names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.definition().name.clone()).collect()
    }

    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        self.tools.iter().filter(|t| t.is_enabled()).map(|t| t.definition()).collect()
    }

    pub fn llm_tool_definitions(&self) -> Vec<LLMToolDefinition> {
        self.tool_definitions().iter().map(|d| d.to_llm_definition()).collect()
    }

    pub async fn execute_tool_call(&self, call: &ToolCall) -> Result<ToolOutput> {
        let tool = self.tools.iter()
            .find(|t| t.definition().name == call.name)
            .ok_or_else(|| Error::execution_failed(&call.name, "Tool not found"))?;
        tool.execute(call.arguments.clone()).await
    }
}

impl Default for ToolRegistry {
    fn default() -> Self { Self::new() }
}
