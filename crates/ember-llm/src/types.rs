//! Core LLM types.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn system(content: &str) -> Self {
        Self { role: Role::System, content: content.to_owned(), tool_call_id: None, tool_calls: vec![] }
    }
    pub fn user(content: &str) -> Self {
        Self { role: Role::User, content: content.to_owned(), tool_call_id: None, tool_calls: vec![] }
    }
    pub fn assistant(content: &str) -> Self {
        Self { role: Role::Assistant, content: content.to_owned(), tool_call_id: None, tool_calls: vec![] }
    }
    pub fn tool_result(id: &str, content: &str) -> Self {
        Self { role: Role::Tool, content: content.to_owned(), tool_call_id: Some(id.to_owned()), tool_calls: vec![] }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

impl TokenUsage {
    pub fn new(input: u32, output: u32) -> Self {
        Self { input_tokens: input, output_tokens: output }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub tools: Vec<LLMToolDefinition>,
    pub stream: bool,
}

impl CompletionRequest {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            messages: vec![],
            temperature: None,
            max_tokens: None,
            tools: vec![],
            stream: false,
        }
    }
    pub fn with_message(mut self, msg: Message) -> Self {
        self.messages.push(msg);
        self
    }
    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.temperature = Some(temp);
        self
    }
    pub fn with_tools(mut self, tools: Vec<LLMToolDefinition>) -> Self {
        self.tools = tools;
        self
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: TokenUsage,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct StreamChunk {
    pub content: Option<String>,
    pub done: bool,
}
