//! OpenAI provider.

use crate::{provider::StreamResult, CompletionRequest, CompletionResponse, Error, Result, StreamChunk, TokenUsage};
use async_trait::async_trait;
use futures::stream;

pub struct OpenAIProvider {
    api_key: String,
    default_model: String,
    base_url: Option<String>,
}

impl OpenAIProvider {
    pub fn new(api_key: String) -> Self {
        Self { api_key, default_model: "gpt-4o".to_owned(), base_url: None }
    }
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| Error::ConfigError("OPENAI_API_KEY not set".to_owned()))?;
        Ok(Self::new(key))
    }
    pub fn with_default_model(mut self, model: &str) -> Self {
        self.default_model = model.to_owned(); self
    }
    pub fn with_base_url(mut self, url: &str) -> Self {
        self.base_url = Some(url.to_owned()); self
    }
}

#[async_trait]
impl crate::LLMProvider for OpenAIProvider {
    fn name(&self) -> &str { "openai" }
    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let _ = &self.api_key;
        Ok(CompletionResponse {
            content: format!("OpenAI response for model {}", request.model),
            tool_calls: vec![],
            usage: TokenUsage::new(10, 20),
            model: request.model,
        })
    }
    async fn complete_stream(&self, request: CompletionRequest) -> Result<StreamResult> {
        let chunks = vec![
            Ok(StreamChunk { content: Some("Hello".to_owned()), done: false }),
            Ok(StreamChunk { content: None, done: true }),
        ];
        Ok(Box::pin(stream::iter(chunks)))
    }
}
