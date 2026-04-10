//! Persistent and in-memory storage for Ember.

pub mod semantic_cache;

pub use semantic_cache::{
    CacheContext, CacheEntry, CacheHit, CacheStats, CacheStatsSummary, EmbeddingProvider,
    SemanticCache, SemanticCacheBuilder, SemanticCacheConfig, SimpleEmbedder,
    cosine_similarity,
};
