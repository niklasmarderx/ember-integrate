//! Ollama local provider.

use crate::{provider::StreamResult, CompletionRequest, CompletionResponse, Result, StreamChunk, TokenUsage};
use async_trait::async_trait;
use futures::stream;

pub struct OllamaProvider {
    base_url: String,
    default_model: String,
}

impl OllamaProvider {
    pub fn new() -> Self {
        Self { base_url: "http://localhost:11434".to_owned(), default_model: "llama3.2".to_owned() }
    }
    pub fn with_base_url(mut self, url: &str) -> Self {
        self.base_url = url.to_owned(); self
    }
    pub fn with_default_model(mut self, model: &str) -> Self {
        self.default_model = model.to_owned(); self
    }
}

impl Default for OllamaProvider {
    fn default() -> Self { Self::new() }
}

#[async_trait]
impl crate::LLMProvider for OllamaProvider {
    fn name(&self) -> &str { "ollama" }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let _ = &self.base_url;
        Ok(CompletionResponse {
            content: format!("Ollama response for model {}", request.model),
            tool_calls: vec![],
            usage: TokenUsage::new(10, 20),
            model: request.model,
        })
    }
    async fn complete_stream(&self, request: CompletionRequest) -> Result<StreamResult> {
        let chunks = vec![
            Ok(StreamChunk { content: Some("Ollama".to_owned()), done: false }),
            Ok(StreamChunk { content: None, done: true }),
        ];
        Ok(Box::pin(stream::iter(chunks)))
    }
}
