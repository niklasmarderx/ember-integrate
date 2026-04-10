//! Multi-model router for intelligent provider selection.
//!
//! Provides three complementary routing strategies:
//!
//! - **`LLMRouter`** – pattern-based routing: routes requests to providers
//!   based on regex rules applied to the last user message.
//!
//! - **`FallbackRouter`** – alias-based routing with automatic failover:
//!   resolves human-readable aliases (`fast`, `smart`, `code`, `local`) to an
//!   ordered list of [`ModelCandidate`]s and retries the next candidate on
//!   retryable errors.
//!
//! - **`CascadeRouter`** – complexity-aware routing exposed as `--model auto`:
//!   scores the prompt with a fast keyword/length heuristic, then routes
//!   *simple* prompts to cheap/fast models and *complex* prompts to powerful
//!   models, with within-tier fallback on retryable errors.

use regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, warn};

use crate::{CompletionRequest, CompletionResponse, Error, LLMProvider, Result};

// ─────────────────────────────────────────────────────────────────────────────
// Model aliases and candidates
// ─────────────────────────────────────────────────────────────────────────────

/// A single model/provider option within an alias group.
///
/// Candidates within an alias are tried in priority order (lowest index first).
#[derive(Debug, Clone)]
pub struct ModelCandidate {
    /// Provider name (must match a key registered at runtime).
    pub provider: &'static str,
    /// Concrete model identifier forwarded in the API request.
    pub model: String,
    /// Approximate cost in USD per 1 million input tokens (0.0 = unknown/local).
    pub cost_per_million_input: f64,
}

impl ModelCandidate {
    pub fn new(
        provider: &'static str,
        model: impl Into<String>,
        cost_per_million_input: f64,
    ) -> Self {
        Self { provider, model: model.into(), cost_per_million_input }
    }
}

/// A named alias that expands to an ordered list of [`ModelCandidate`]s.
#[derive(Debug, Clone)]
pub struct ModelAlias {
    pub alias: &'static str,
    pub candidates: Vec<ModelCandidate>,
}

/// Return the built-in model alias table.
///
/// Aliases:
/// - `fast`  – cheapest models first (haiku → gpt-4o-mini → gemini-flash)
/// - `smart` – highest-quality models first (opus → gpt-4o → gemini-pro)
/// - `code`  – code-optimised models (sonnet → gpt-4o → deepseek-coder)
/// - `local` – locally-served Ollama models (no API cost)
/// - `auto`  – dynamically chosen by [`CascadeRouter`] based on prompt complexity
pub fn builtin_aliases() -> Vec<ModelAlias> {
    vec![
        ModelAlias {
            alias: "fast",
            candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-haiku-20240307", 1.0),
                ModelCandidate::new("openai", "gpt-4o-mini", 0.15),
                ModelCandidate::new("gemini", "gemini-1.5-flash", 0.075),
            ],
        },
        ModelAlias {
            alias: "smart",
            candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-opus-20240229", 15.0),
                ModelCandidate::new("openai", "gpt-4o", 2.50),
                ModelCandidate::new("gemini", "gemini-1.5-pro", 3.50),
            ],
        },
        ModelAlias {
            alias: "code",
            candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-5-sonnet-20241022", 3.0),
                ModelCandidate::new("openai", "gpt-4o", 2.50),
                ModelCandidate::new("deepseek", "deepseek-coder", 0.14),
            ],
        },
        ModelAlias {
            alias: "local",
            candidates: vec![
                ModelCandidate::new("ollama", "llama3.2", 0.0),
                ModelCandidate::new("ollama", "qwen2.5-coder", 0.0),
                ModelCandidate::new("ollama", "deepseek-r1:8b", 0.0),
            ],
        },
        // "auto" is a sentinel – CascadeRouter resolves it at runtime.
        // The candidates here are never used directly; they exist so that
        // `is_model_alias("auto")` returns `true`.
        ModelAlias {
            alias: "auto",
            candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-haiku-20240307", 1.0),
                ModelCandidate::new("anthropic", "claude-3-opus-20240229", 15.0),
            ],
        },
    ]
}

/// Resolve a model alias string to its ordered candidate list.
///
/// Returns an empty `Vec` when `alias` is not a known alias.
pub fn resolve_model_alias(alias: &str) -> Vec<ModelCandidate> {
    let lower = alias.to_lowercase();
    builtin_aliases()
        .into_iter()
        .find(|a| a.alias == lower.as_str())
        .map(|a| a.candidates)
        .unwrap_or_default()
}

/// Return `true` when a string is a known built-in alias.
pub fn is_model_alias(name: &str) -> bool {
    let lower = name.to_lowercase();
    builtin_aliases().iter().any(|a| a.alias == lower.as_str())
}

// ─────────────────────────────────────────────────────────────────────────────
// FallbackRouter
// ─────────────────────────────────────────────────────────────────────────────

fn is_retryable(err: &Error) -> bool {
    let msg = err.to_string().to_lowercase();
    msg.contains("429")
        || msg.contains("rate limit")
        || msg.contains("too many requests")
        || msg.contains("500")
        || msg.contains("502")
        || msg.contains("503")
        || msg.contains("server error")
        || msg.contains("service unavailable")
}

/// A router that resolves model aliases and falls back to the next candidate
/// when a request fails with a retryable error.
pub struct FallbackRouter {
    providers: HashMap<String, Arc<dyn LLMProvider>>,
}

impl Default for FallbackRouter {
    fn default() -> Self { Self::new() }
}

impl FallbackRouter {
    pub fn new() -> Self {
        Self { providers: HashMap::new() }
    }

    pub fn register(&mut self, name: impl Into<String>, provider: Arc<dyn LLMProvider>) {
        self.providers.insert(name.into(), provider);
    }

    pub fn with_provider(mut self, name: impl Into<String>, provider: Arc<dyn LLMProvider>) -> Self {
        self.register(name, provider);
        self
    }

    pub fn provider_names(&self) -> Vec<&str> {
        self.providers.keys().map(String::as_str).collect()
    }

    fn candidates_for(&self, model: &str) -> Vec<ModelCandidate> {
        let resolved = resolve_model_alias(model);
        if !resolved.is_empty() {
            resolved
        } else {
            let provider = self
                .providers
                .keys()
                .find(|p| model.to_lowercase().contains(p.as_str()))
                .cloned()
                .or_else(|| self.providers.keys().next().cloned())
                .unwrap_or_default();
            vec![ModelCandidate::new(
                Box::leak(provider.into_boxed_str()),
                model,
                0.0,
            )]
        }
    }

    pub async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let alias_or_model = request.model.clone();
        let candidates = self.candidates_for(&alias_or_model);

        if candidates.is_empty() {
            return Err(Error::ConfigError(format!(
                "No candidates found for model '{}'",
                alias_or_model
            )));
        }

        let mut last_err: Option<Error> = None;

        for candidate in &candidates {
            let provider = match self.providers.get(candidate.provider) {
                Some(p) => p,
                None => {
                    debug!(provider = candidate.provider, "Provider not registered, skipping");
                    continue;
                }
            };

            let mut req = request.clone();
            req.model = candidate.model.clone();

            match provider.complete(req).await {
                Ok(response) => return Ok(response),
                Err(e) if is_retryable(&e) => {
                    warn!(provider = candidate.provider, error = %e, "Retryable error, trying next");
                    last_err = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(last_err.unwrap_or_else(|| {
            Error::ConfigError(format!("All candidates exhausted for '{}'", alias_or_model))
        }))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// LLMRouter (pattern-based)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct RoutingRule {
    pub pattern: Regex,
    pub provider: String,
    pub priority: i32,
}

impl RoutingRule {
    pub fn new(pattern: &str, provider: impl Into<String>) -> Result<Self> {
        Ok(Self {
            pattern: Regex::new(pattern)
                .map_err(|e| crate::Error::ConfigError(format!("Invalid regex: {}", e)))?,
            provider: provider.into(),
            priority: 0,
        })
    }

    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    pub fn matches(&self, message: &str) -> bool {
        self.pattern.is_match(message)
    }
}

pub struct LLMRouter {
    providers: HashMap<String, Arc<dyn LLMProvider>>,
    rules: Vec<RoutingRule>,
    default_provider: String,
}

impl LLMRouter {
    pub fn new(default_provider: impl Into<String>) -> Self {
        Self {
            providers: HashMap::new(),
            rules: Vec::new(),
            default_provider: default_provider.into(),
        }
    }

    pub fn with_provider(mut self, name: impl Into<String>, provider: Arc<dyn LLMProvider>) -> Self {
        self.providers.insert(name.into(), provider);
        self
    }

    pub fn with_rule(mut self, rule: RoutingRule) -> Self {
        self.rules.push(rule);
        self.rules.sort_by(|a, b| b.priority.cmp(&a.priority));
        self
    }

    pub fn route(&self, message: &str) -> Option<&Arc<dyn LLMProvider>> {
        for rule in &self.rules {
            if rule.matches(message) {
                if let Some(provider) = self.providers.get(&rule.provider) {
                    return Some(provider);
                }
            }
        }
        self.providers.get(&self.default_provider)
    }

    pub fn get_provider(&self, name: &str) -> Option<&Arc<dyn LLMProvider>> {
        self.providers.get(name)
    }

    pub fn list_providers(&self) -> Vec<&str> {
        self.providers.keys().map(|s| s.as_str()).collect()
    }

    pub async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let last_message = request
            .messages
            .iter()
            .rev()
            .find(|m| matches!(m.role, crate::Role::User))
            .map(|m| m.content.as_str())
            .unwrap_or("");

        let provider = self
            .route(last_message)
            .ok_or_else(|| crate::Error::ConfigError("No provider available".to_string()))?;

        provider.complete(request).await
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CascadeRouter — complexity-aware automatic model selection (--model auto)
// ─────────────────────────────────────────────────────────────────────────────

/// Complexity bucket assigned to a prompt by [`PromptComplexityAnalyzer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptComplexity {
    /// Short, factual, or tutorial-style prompts → fast/cheap models.
    Simple,
    /// Architecture, design, refactoring, or large prompts → powerful models.
    Complex,
}

/// Lightweight heuristic scorer that classifies a prompt as `Simple` or
/// `Complex` without any ML inference.
///
/// # Scoring rules
///
/// | Signal                                   | Δ score |
/// |------------------------------------------|---------|
/// | Message length > 500 chars               | +2      |
/// | Message length > 200 chars               | +1      |
/// | Contains a fenced code block (` ``` `)   | +2      |
/// | Complex keyword (refactor/architect/…)   | +2 each |
/// | Simple keyword (explain/what is/how to…) | −1 each |
///
/// Final score ≥ 3 → `Complex`; otherwise → `Simple`.
#[derive(Debug, Clone, Default)]
pub struct PromptComplexityAnalyzer;

impl PromptComplexityAnalyzer {
    pub fn new() -> Self { Self }

    /// Classify `prompt` and return its [`PromptComplexity`].
    pub fn analyze(&self, prompt: &str) -> PromptComplexity {
        if self.score(prompt) >= 2 {
            PromptComplexity::Complex
        } else {
            PromptComplexity::Simple
        }
    }

    /// Return the raw integer score (higher = more complex).
    ///
    /// Exposed so callers can apply their own threshold if needed.
    pub fn score(&self, prompt: &str) -> i32 {
        let lower = prompt.to_lowercase();
        let mut score: i32 = 0;

        // ── Length heuristic ─────────────────────────────────────────────────
        let len = prompt.len();
        if len > 500 {
            score += 2;
        } else if len > 200 {
            score += 1;
        }

        // ── Code block presence ──────────────────────────────────────────────
        if lower.contains("```") {
            score += 2;
        }

        // ── Complex-task keywords ────────────────────────────────────────────
        const COMPLEX_KEYWORDS: &[&str] = &[
            "refactor",
            "architect",
            "architecture",
            "design",
            "implement",
            "optimize",
            "optimise",
            "debug",
            "analyze",
            "analyse",
            "review",
            "migrate",
            "integrate",
            "build",
            "create",
            "generate",
            "develop",
            "improve",
        ];
        for kw in COMPLEX_KEYWORDS {
            if lower.contains(kw) {
                score += 2;
            }
        }

        // ── Simple-query keywords (reduce score) ─────────────────────────────
        const SIMPLE_KEYWORDS: &[&str] = &[
            "explain",
            "what is",
            "what's",
            "how to",
            "how do",
            "define",
            "meaning of",
            "tell me",
            "show me",
            "list",
            "examples of",
        ];
        for kw in SIMPLE_KEYWORDS {
            if lower.contains(kw) {
                score -= 1;
            }
        }

        score
    }
}

/// A router that inspects each prompt's complexity and automatically selects
/// between fast/cheap models (for simple prompts) and powerful models (for
/// complex prompts).
///
/// Exposed via `--model auto` in the CLI.
///
/// # Model groups (defaults)
///
/// | Complexity | Candidates (in order)                              |
/// |------------|----------------------------------------------------|
/// | Simple     | claude-3-haiku → gpt-4o-mini → gemini-flash       |
/// | Complex    | claude-3-opus → gpt-5 → gemini-1.5-pro            |
///
/// Both groups can be overridden with
/// [`CascadeRouter::with_simple_candidates`] /
/// [`CascadeRouter::with_complex_candidates`].
///
/// # Example
/// ```rust,no_run
/// use std::sync::Arc;
/// use ember_llm::router::CascadeRouter;
/// use ember_llm::{CompletionRequest, Message};
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let router = CascadeRouter::new();
/// // router.register("anthropic", Arc::new(provider));
/// let _req = CompletionRequest::new("auto")
///     .with_message(Message::user("What is Rust?"));
/// # Ok(())
/// # }
/// ```
pub struct CascadeRouter {
    providers: HashMap<String, Arc<dyn LLMProvider>>,
    /// Candidates tried for simple prompts (priority order).
    simple_candidates: Vec<ModelCandidate>,
    /// Candidates tried for complex prompts (priority order).
    complex_candidates: Vec<ModelCandidate>,
    analyzer: PromptComplexityAnalyzer,
}

impl Default for CascadeRouter {
    fn default() -> Self { Self::new() }
}

impl CascadeRouter {
    /// Create a `CascadeRouter` with the built-in model groups.
    pub fn new() -> Self {
        Self {
            providers: HashMap::new(),
            simple_candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-haiku-20240307", 1.0),
                ModelCandidate::new("openai", "gpt-4o-mini", 0.15),
                ModelCandidate::new("gemini", "gemini-1.5-flash", 0.075),
            ],
            complex_candidates: vec![
                ModelCandidate::new("anthropic", "claude-3-opus-20240229", 15.0),
                ModelCandidate::new("openai", "gpt-5", 10.0),
                ModelCandidate::new("gemini", "gemini-1.5-pro", 3.50),
            ],
            analyzer: PromptComplexityAnalyzer::new(),
        }
    }

    /// Override the candidate list used for simple prompts.
    pub fn with_simple_candidates(mut self, candidates: Vec<ModelCandidate>) -> Self {
        self.simple_candidates = candidates;
        self
    }

    /// Override the candidate list used for complex prompts.
    pub fn with_complex_candidates(mut self, candidates: Vec<ModelCandidate>) -> Self {
        self.complex_candidates = candidates;
        self
    }

    /// Register a provider under `name`.
    pub fn register(&mut self, name: impl Into<String>, provider: Arc<dyn LLMProvider>) {
        self.providers.insert(name.into(), provider);
    }

    /// Builder-style variant of [`register`].
    pub fn with_provider(mut self, name: impl Into<String>, provider: Arc<dyn LLMProvider>) -> Self {
        self.register(name, provider);
        self
    }

    /// Classify the last user message in `request` and return the appropriate
    /// candidate slice plus the detected complexity.
    pub fn candidates_for_request<'a>(
        &'a self,
        request: &CompletionRequest,
    ) -> (&'a [ModelCandidate], PromptComplexity) {
        let last_user = request
            .messages
            .iter()
            .rev()
            .find(|m| matches!(m.role, crate::Role::User))
            .map(|m| m.content.as_str())
            .unwrap_or("");

        let complexity = self.analyzer.analyze(last_user);
        let candidates = match complexity {
            PromptComplexity::Simple => &self.simple_candidates,
            PromptComplexity::Complex => &self.complex_candidates,
        };
        (candidates, complexity)
    }

    /// Send a completion request, routing to the appropriate model tier and
    /// falling over within that tier on retryable errors.
    ///
    /// If the model in `request` is `"auto"` the complexity-based selection is
    /// applied; otherwise the request is forwarded as a literal model name.
    pub async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        let (candidates, complexity) = self.candidates_for_request(&request);

        debug!(
            complexity = ?complexity,
            candidate_count = candidates.len(),
            "CascadeRouter selected tier"
        );

        let mut last_err: Option<Error> = None;

        for candidate in candidates {
            let provider = match self.providers.get(candidate.provider) {
                Some(p) => p,
                None => {
                    debug!(
                        provider = candidate.provider,
                        "Provider not registered, skipping cascade candidate"
                    );
                    continue;
                }
            };

            let mut req = request.clone();
            req.model = candidate.model.clone();

            debug!(
                provider = candidate.provider,
                model = %candidate.model,
                "CascadeRouter trying candidate"
            );

            match provider.complete(req).await {
                Ok(response) => return Ok(response),
                Err(e) if is_retryable(&e) => {
                    warn!(
                        provider = candidate.provider,
                        model = %candidate.model,
                        error = %e,
                        "Retryable error in cascade, trying next candidate"
                    );
                    last_err = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(last_err.unwrap_or_else(|| {
            Error::ConfigError(
                "CascadeRouter: all candidates exhausted (no providers registered?)".to_owned(),
            )
        }))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── RoutingRule ──────────────────────────────────────────────────────────

    #[test]
    fn test_routing_rule() {
        let rule = RoutingRule::new(r"(?i)code|programming|debug", "anthropic").unwrap();
        assert!(rule.matches("Help me debug this code"));
        assert!(!rule.matches("What's the weather?"));
    }

    // ── resolve_model_alias ──────────────────────────────────────────────────

    #[test]
    fn resolve_fast_alias() {
        let candidates = resolve_model_alias("fast");
        assert!(!candidates.is_empty());
        assert!(candidates[0].model.contains("haiku"));
    }

    #[test]
    fn resolve_smart_alias() {
        let candidates = resolve_model_alias("smart");
        assert!(!candidates.is_empty());
        assert!(candidates[0].model.contains("opus"));
    }

    #[test]
    fn resolve_unknown_alias_returns_empty() {
        assert!(resolve_model_alias("definitely-not-an-alias").is_empty());
    }

    #[test]
    fn is_model_alias_detects_known() {
        assert!(is_model_alias("fast"));
        assert!(is_model_alias("FAST"));
        assert!(is_model_alias("smart"));
        assert!(is_model_alias("auto"));
    }

    #[test]
    fn is_model_alias_rejects_literal_names() {
        assert!(!is_model_alias("gpt-4o"));
        assert!(!is_model_alias("claude-3-5-sonnet-20241022"));
    }

    // ── retryable detection ──────────────────────────────────────────────────

    #[test]
    fn rate_limit_error_is_retryable() {
        let err = Error::ApiError { status: 429, message: "429 rate limit".to_owned(), provider: "openai".to_owned() };
        assert!(is_retryable(&err));
    }

    #[test]
    fn auth_error_is_not_retryable() {
        let err = Error::ApiError { status: 401, message: "401 unauthorized".to_owned(), provider: "openai".to_owned() };
        assert!(!is_retryable(&err));
    }

    // ── FallbackRouter ───────────────────────────────────────────────────────

    #[test]
    fn fallback_router_provider_registration() {
        use crate::mock::MockProvider;
        let mut router = FallbackRouter::new();
        router.register("mock", Arc::new(MockProvider::new()));
        assert!(router.provider_names().contains(&"mock"));
    }

    // ── PromptComplexityAnalyzer ─────────────────────────────────────────────

    #[test]
    fn simple_short_question_scores_simple() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(a.analyze("What is Rust?"), PromptComplexity::Simple);
    }

    #[test]
    fn explain_keyword_scores_simple() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(
            a.analyze("Explain how async/await works."),
            PromptComplexity::Simple
        );
    }

    #[test]
    fn refactor_keyword_scores_complex() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(
            a.analyze("Refactor this module to use the builder pattern."),
            PromptComplexity::Complex
        );
    }

    #[test]
    fn architect_keyword_scores_complex() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(
            a.analyze("Architect a distributed caching system."),
            PromptComplexity::Complex
        );
    }

    #[test]
    fn design_keyword_scores_complex() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(
            a.analyze("Design a REST API for user management."),
            PromptComplexity::Complex
        );
    }

    #[test]
    fn code_block_scores_complex() {
        let a = PromptComplexityAnalyzer::new();
        assert_eq!(
            a.analyze("Review this:\n```rust\nfn foo() {}\n```"),
            PromptComplexity::Complex
        );
    }

    #[test]
    fn long_prompt_scores_complex() {
        let a = PromptComplexityAnalyzer::new();
        let long = "word ".repeat(120); // 600 chars
        assert_eq!(a.analyze(&long), PromptComplexity::Complex);
    }

    #[test]
    fn auto_alias_is_recognized() {
        assert!(is_model_alias("auto"));
        assert!(is_model_alias("AUTO"));
    }

    // ── CascadeRouter ────────────────────────────────────────────────────────

    #[test]
    fn cascade_router_provider_registration() {
        use crate::mock::MockProvider;
        let mut router = CascadeRouter::new();
        router.register("mock", Arc::new(MockProvider::new()));
        assert!(router.providers.contains_key("mock"));
    }

    #[test]
    fn cascade_router_builder_pattern() {
        use crate::mock::MockProvider;
        let router = CascadeRouter::new()
            .with_provider("mock", Arc::new(MockProvider::new()));
        assert!(router.providers.contains_key("mock"));
    }

    #[test]
    fn cascade_router_simple_candidates_override() {
        let router = CascadeRouter::new()
            .with_simple_candidates(vec![ModelCandidate::new("openai", "gpt-4o-mini", 0.15)]);
        assert_eq!(router.simple_candidates.len(), 1);
        assert_eq!(router.simple_candidates[0].model, "gpt-4o-mini");
    }

    #[test]
    fn cascade_router_routes_simple_to_cheap_tier() {
        use crate::Message;
        let router = CascadeRouter::new();
        let req = CompletionRequest::new("auto").with_message(Message::user("What is Rust?"));
        let (candidates, complexity) = router.candidates_for_request(&req);
        assert_eq!(complexity, PromptComplexity::Simple);
        assert!(candidates[0].model.contains("haiku"));
    }

    #[test]
    fn cascade_router_routes_complex_to_power_tier() {
        use crate::Message;
        let router = CascadeRouter::new();
        let req = CompletionRequest::new("auto")
            .with_message(Message::user("Refactor and architect a new distributed system design."));
        let (candidates, complexity) = router.candidates_for_request(&req);
        assert_eq!(complexity, PromptComplexity::Complex);
        assert!(candidates[0].model.contains("opus"));
    }
}
