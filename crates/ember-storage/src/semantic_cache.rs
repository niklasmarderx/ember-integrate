//! Semantic Caching for LLM Responses.
//!
//! Uses cosine similarity over simple hash-based embeddings to return
//! cached responses for semantically similar queries.

use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tracing::{debug, info};

// ── Config ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct SemanticCacheConfig {
    pub similarity_threshold: f32,
    pub max_entries: usize,
    pub default_ttl_seconds: u64,
    pub context_aware: bool,
}

impl Default for SemanticCacheConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: 0.95,
            max_entries: 10_000,
            default_ttl_seconds: 3600,
            context_aware: true,
        }
    }
}

// ── Cache entry ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub query: String,
    pub embedding: Vec<f32>,
    pub response: String,
    pub context_hash: u64,
    pub created_at: DateTime<Utc>,
    pub ttl_seconds: u64,
    pub hit_count: u64,
    pub model: String,
    pub response_tokens: u32,
    pub last_accessed: DateTime<Utc>,
}

impl CacheEntry {
    pub fn is_expired(&self) -> bool {
        let age = Utc::now().signed_duration_since(self.created_at);
        age.num_seconds() as u64 >= self.ttl_seconds
    }
}

// ── Cache context ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct CacheContext {
    pub system_prompt: Option<String>,
    pub conversation_summary: Option<String>,
    pub model: Option<String>,
    pub temperature: Option<f32>,
}

impl CacheContext {
    pub fn compute_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        if let Some(ref s) = self.system_prompt { s.hash(&mut h); }
        if let Some(ref s) = self.conversation_summary { s.hash(&mut h); }
        if let Some(ref m) = self.model { m.hash(&mut h); }
        h.finish()
    }
}

// ── Stats ──────────────────────────────────────────────────────────────────

#[derive(Debug, Default)]
pub struct CacheStats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub total_hit_similarity: AtomicU64,
    pub estimated_tokens_saved: AtomicU64,
    pub estimated_cost_saved_millicents: AtomicU64,
}

impl CacheStats {
    pub fn record_hit(&self, similarity: f32, tokens_saved: u32) {
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.total_hit_similarity.fetch_add((similarity * 1000.0) as u64, Ordering::Relaxed);
        self.estimated_tokens_saved.fetch_add(tokens_saved as u64, Ordering::Relaxed);
        self.estimated_cost_saved_millicents
            .fetch_add((tokens_saved as f64 * 0.2) as u64, Ordering::Relaxed);
    }

    pub fn record_miss(&self) {
        self.misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn hit_rate(&self) -> f64 {
        let hits = self.hits.load(Ordering::Relaxed);
        let total = hits + self.misses.load(Ordering::Relaxed);
        if total == 0 { 0.0 } else { hits as f64 / total as f64 }
    }

    pub fn average_hit_similarity(&self) -> f32 {
        let hits = self.hits.load(Ordering::Relaxed);
        let total_sim = self.total_hit_similarity.load(Ordering::Relaxed);
        if hits == 0 { 0.0 } else { (total_sim as f32 / hits as f32) / 1000.0 }
    }

    pub fn estimated_savings_usd(&self) -> f64 {
        self.estimated_cost_saved_millicents.load(Ordering::Relaxed) as f64 / 100_000.0
    }

    pub fn summary(&self) -> CacheStatsSummary {
        CacheStatsSummary {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            hit_rate: self.hit_rate(),
            average_similarity: self.average_hit_similarity(),
            tokens_saved: self.estimated_tokens_saved.load(Ordering::Relaxed),
            estimated_savings_usd: self.estimated_savings_usd(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStatsSummary {
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub average_similarity: f32,
    pub tokens_saved: u64,
    pub estimated_savings_usd: f64,
}

// ── Embedding provider ─────────────────────────────────────────────────────

pub trait EmbeddingProvider: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f32>, String>;
    fn dimension(&self) -> usize;
}

#[derive(Debug, Clone)]
pub struct SimpleEmbedder {
    dimension: usize,
}

impl Default for SimpleEmbedder {
    fn default() -> Self {
        Self::new(384)
    }
}

impl SimpleEmbedder {
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }

    fn hash_embedding(&self, text: &str) -> Vec<f32> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut embedding = vec![0.0f32; self.dimension];
        for (i, word) in words.iter().enumerate() {
            let mut h = DefaultHasher::new();
            word.to_lowercase().hash(&mut h);
            let hash = h.finish();
            for j in 0..8 {
                let idx = ((hash >> (j * 8)) as usize + i * 7) % self.dimension;
                embedding[idx] += 1.0;
            }
        }
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 { for x in &mut embedding { *x /= norm; } }
        embedding
    }
}

impl EmbeddingProvider for SimpleEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        Ok(self.hash_embedding(text))
    }
    fn dimension(&self) -> usize {
        self.dimension
    }
}

// ── Cosine similarity ──────────────────────────────────────────────────────

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() { return 0.0; }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

// ── Cache hit ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct CacheHit {
    pub response: String,
    pub similarity: f32,
    pub original_query: String,
    pub hit_count: u64,
}

// ── Semantic cache ─────────────────────────────────────────────────────────

pub struct SemanticCache {
    entries: RwLock<Vec<CacheEntry>>,
    embedder: Arc<dyn EmbeddingProvider>,
    config: SemanticCacheConfig,
    stats: Arc<CacheStats>,
}

impl SemanticCache {
    pub fn new(config: SemanticCacheConfig) -> Self {
        Self {
            entries: RwLock::new(Vec::new()),
            embedder: Arc::new(SimpleEmbedder::default()),
            config,
            stats: Arc::new(CacheStats::default()),
        }
    }

    pub fn with_embedder(config: SemanticCacheConfig, embedder: Arc<dyn EmbeddingProvider>) -> Self {
        Self { entries: RwLock::new(Vec::new()), embedder, config, stats: Arc::new(CacheStats::default()) }
    }

    /// Look up a cached response for `query` in the given context.
    pub fn get(&self, query: &str, context: &CacheContext) -> Option<CacheHit> {
        let query_embedding = self.embedder.embed(query).ok()?;
        let context_hash = if self.config.context_aware { context.compute_hash() } else { 0 };

        let mut entries = self.entries.write();
        let mut best: Option<(usize, f32)> = None;

        for (idx, entry) in entries.iter().enumerate() {
            if self.config.context_aware && entry.context_hash != context_hash { continue; }
            if entry.is_expired() { continue; }
            let sim = cosine_similarity(&query_embedding, &entry.embedding);
            if sim >= self.config.similarity_threshold && best.map(|(_, s)| sim > s).unwrap_or(true) {
                best = Some((idx, sim));
            }
        }

        if let Some((idx, sim)) = best {
            let entry = &mut entries[idx];
            entry.last_accessed = Utc::now();
            entry.hit_count += 1;
            let response = entry.response.clone();
            let tokens = entry.response_tokens;
            let original_query = entry.query.clone();
            let hit_count = entry.hit_count;
            self.stats.record_hit(sim, tokens);
            debug!(similarity = sim, query = query, "Semantic cache hit");
            return Some(CacheHit { response, similarity: sim, original_query, hit_count });
        }

        self.stats.record_miss();
        None
    }

    /// Store a response in the cache.
    pub fn put(&self, query: &str, response: &str, context: &CacheContext, model: &str) -> Result<(), String> {
        let embedding = self.embedder.embed(query)?;
        let context_hash = if self.config.context_aware { context.compute_hash() } else { 0 };
        let response_tokens = (response.len() / 4) as u32;

        let entry = CacheEntry {
            query: query.to_owned(),
            embedding,
            response: response.to_owned(),
            context_hash,
            created_at: Utc::now(),
            ttl_seconds: self.config.default_ttl_seconds,
            hit_count: 0,
            model: model.to_owned(),
            response_tokens,
            last_accessed: Utc::now(),
        };

        let mut entries = self.entries.write();
        entries.retain(|e| !e.is_expired());
        if entries.len() >= self.config.max_entries {
            self.evict_lru(&mut entries);
        }
        entries.push(entry);
        debug!(query = query, model = model, "Cached response");
        Ok(())
    }

    fn evict_lru(&self, entries: &mut Vec<CacheEntry>) {
        if entries.is_empty() { return; }
        entries.sort_by(|a, b| a.last_accessed.cmp(&b.last_accessed));
        let to_remove = (entries.len() / 10).max(1);
        entries.drain(0..to_remove);
        debug!(removed = to_remove, "Evicted LRU cache entries");
    }

    pub fn clear(&self) {
        self.entries.write().clear();
        info!("Semantic cache cleared");
    }

    pub fn len(&self) -> usize {
        self.entries.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.read().is_empty()
    }

    pub fn stats(&self) -> CacheStatsSummary {
        self.stats.summary()
    }

    pub fn config(&self) -> &SemanticCacheConfig {
        &self.config
    }
}

// ── Builder ────────────────────────────────────────────────────────────────

#[derive(Default)]
pub struct SemanticCacheBuilder {
    config: SemanticCacheConfig,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
}

impl SemanticCacheBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn similarity_threshold(mut self, threshold: f32) -> Self {
        self.config.similarity_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    pub fn max_entries(mut self, max: usize) -> Self {
        self.config.max_entries = max;
        self
    }

    pub fn default_ttl_seconds(mut self, ttl: u64) -> Self {
        self.config.default_ttl_seconds = ttl;
        self
    }

    pub fn context_aware(mut self, aware: bool) -> Self {
        self.config.context_aware = aware;
        self
    }

    pub fn embedder(mut self, embedder: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    pub fn build(self) -> SemanticCache {
        match self.embedder {
            Some(e) => SemanticCache::with_embedder(self.config, e),
            None => SemanticCache::new(self.config),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_same_vector() {
        let a = vec![1.0f32, 0.0, 0.0];
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 0.001);
    }

    #[test]
    fn cosine_orthogonal() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        assert!(cosine_similarity(&a, &b).abs() < 0.001);
    }

    #[test]
    fn embedder_deterministic() {
        let e = SimpleEmbedder::default();
        assert_eq!(e.embed("hello").unwrap(), e.embed("hello").unwrap());
    }

    #[test]
    fn cache_put_get_exact() {
        let cache = SemanticCacheBuilder::new().similarity_threshold(0.9).build();
        let ctx = CacheContext::default();
        cache.put("What is Paris?", "Paris is the capital of France.", &ctx, "gpt-4").unwrap();
        let hit = cache.get("What is Paris?", &ctx);
        assert!(hit.is_some());
        assert!(hit.unwrap().similarity > 0.99);
    }

    #[test]
    fn cache_miss_different_context() {
        let cache = SemanticCacheBuilder::new().context_aware(true).build();
        let ctx1 = CacheContext { system_prompt: Some("You are a pirate".into()), ..Default::default() };
        let ctx2 = CacheContext { system_prompt: Some("You are a chef".into()), ..Default::default() };
        cache.put("Hello", "Ahoy!", &ctx1, "gpt-4").unwrap();
        assert!(cache.get("Hello", &ctx2).is_none());
    }

    #[test]
    fn cache_clear() {
        let cache = SemanticCacheBuilder::new().build();
        let ctx = CacheContext::default();
        cache.put("q", "r", &ctx, "m").unwrap();
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn cache_stats() {
        let cache = SemanticCacheBuilder::new().similarity_threshold(0.9).build();
        let ctx = CacheContext::default();
        let _ = cache.get("x", &ctx); // miss
        cache.put("x", "y", &ctx, "m").unwrap();
        let _ = cache.get("x", &ctx); // hit
        let s = cache.stats();
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 1);
    }
}
