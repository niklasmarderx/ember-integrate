//! Mock provider for testing.

use crate::{provider::StreamResult, CompletionRequest, CompletionResponse, Result, StreamChunk, TokenUsage};
use async_trait::async_trait;
use futures::stream;

pub struct MockProvider {
    name: String,
}

impl MockProvider {
    pub fn new() -> Self {
        Self { name: "mock".to_owned() }
    }
}

impl Default for MockProvider {
    fn default() -> Self { Self::new() }
}

#[async_trait]
impl crate::LLMProvider for MockProvider {
    fn name(&self) -> &str { &self.name }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            content: format!("Mock response for {}", request.model),
            tool_calls: vec![],
            usage: TokenUsage::new(5, 10),
            model: request.model,
        })
    }
    async fn complete_stream(&self, _request: CompletionRequest) -> Result<StreamResult> {
        let chunks = vec![Ok(StreamChunk { content: Some("mock".to_owned()), done: true })];
        Ok(Box::pin(stream::iter(chunks)))
    }
}
