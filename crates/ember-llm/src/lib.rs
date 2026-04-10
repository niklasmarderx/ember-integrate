//! # ember-llm
//!
//! LLM provider abstraction layer for Ember.

#![deny(unsafe_code)]

mod error;
mod provider;
mod types;

#[cfg(feature = "openai")]
pub mod openai;

#[cfg(feature = "ollama")]
pub mod ollama;

pub mod router;

#[cfg(any(test, feature = "mock"))]
pub mod mock;

// Re-exports
pub use error::{Error, ErrorCode, Result};
pub use provider::LLMProvider;
pub use types::*;

#[cfg(feature = "openai")]
pub use openai::OpenAIProvider;

#[cfg(feature = "ollama")]
pub use ollama::OllamaProvider;

pub use router::{
    is_model_alias, resolve_model_alias, CascadeRouter, FallbackRouter, LLMRouter, ModelAlias,
    ModelCandidate, PromptComplexity, PromptComplexityAnalyzer,
};

#[cfg(any(test, feature = "mock"))]
pub use mock::MockProvider;
