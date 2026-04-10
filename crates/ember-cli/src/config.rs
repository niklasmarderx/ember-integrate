//! Application configuration.

use serde::{Deserialize, Serialize};

/// Full application configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub provider: ProviderConfig,
    #[serde(default)]
    pub agent: AgentSettings,
    #[serde(default)]
    pub tools: ToolSettings,
    #[serde(default)]
    pub git: GitSettings,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            provider: ProviderConfig::default(),
            agent: AgentSettings::default(),
            tools: ToolSettings::default(),
            git: GitSettings::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    #[serde(default = "default_provider")]
    pub default: String,
    #[serde(default)]
    pub openai: OpenAISettings,
    #[serde(default)]
    pub ollama: OllamaSettings,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            default: default_provider(),
            openai: OpenAISettings::default(),
            ollama: OllamaSettings::default(),
        }
    }
}

fn default_provider() -> String { "openai".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAISettings {
    pub api_key: Option<String>,
    #[serde(default = "default_openai_model")]
    pub model: String,
    pub base_url: Option<String>,
}

impl Default for OpenAISettings {
    fn default() -> Self {
        Self { api_key: None, model: default_openai_model(), base_url: None }
    }
}

fn default_openai_model() -> String { "gpt-4o".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OllamaSettings {
    #[serde(default = "default_ollama_url")]
    pub url: String,
    #[serde(default = "default_ollama_model")]
    pub model: String,
}

impl Default for OllamaSettings {
    fn default() -> Self { Self { url: default_ollama_url(), model: default_ollama_model() } }
}

fn default_ollama_url() -> String { "http://localhost:11434".to_string() }
fn default_ollama_model() -> String { "llama3.2".to_string() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentSettings {
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_true")]
    pub streaming: bool,
}

impl Default for AgentSettings {
    fn default() -> Self {
        Self {
            system_prompt: default_system_prompt(),
            temperature: default_temperature(),
            max_iterations: default_max_iterations(),
            streaming: true,
        }
    }
}

fn default_system_prompt() -> String {
    "You are Ember, a helpful AI assistant.".to_string()
}
fn default_temperature() -> f32 { 0.7 }
fn default_max_iterations() -> usize { 10 }
fn default_true() -> bool { true }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSettings {
    #[serde(default = "default_true")]
    pub shell_enabled: bool,
    #[serde(default = "default_true")]
    pub filesystem_enabled: bool,
    #[serde(default = "default_true")]
    pub web_enabled: bool,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
    #[serde(default = "default_shell_timeout")]
    pub shell_timeout: u64,
}

impl Default for ToolSettings {
    fn default() -> Self {
        Self {
            shell_enabled: true,
            filesystem_enabled: true,
            web_enabled: true,
            allowed_paths: vec![],
            shell_timeout: default_shell_timeout(),
        }
    }
}

fn default_shell_timeout() -> u64 { 30 }

/// Git-specific settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitSettings {
    /// When `true`, Ember automatically stages and commits any file-modifying
    /// tool calls at the end of each agent iteration.
    #[serde(default)]
    pub auto_commit: bool,
    /// Prefix prepended to every auto-generated commit message.
    #[serde(default = "default_auto_commit_prefix")]
    pub auto_commit_prefix: String,
    /// Repository path used by git operations (defaults to current directory).
    pub repo_path: Option<String>,
}

impl Default for GitSettings {
    fn default() -> Self {
        Self {
            auto_commit: false,
            auto_commit_prefix: default_auto_commit_prefix(),
            repo_path: None,
        }
    }
}

fn default_auto_commit_prefix() -> String { "chore(ember): auto-commit".to_string() }
