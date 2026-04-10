//! Slash command system for the Ember REPL.
//!
//! Provides parsing, a command registry with descriptions, and completion helpers.
//!
//! # Example
//!
//! ```rust
//! use ember_cli::commands::slash::SlashCommand;
//! let cmd = SlashCommand::parse("/model gpt-4o");
//! assert_eq!(cmd, Some(SlashCommand::Model { model: Some("gpt-4o".into()) }));
//! ```

#![allow(dead_code)]

// ─────────────────────────────────────────────────────────────────────────────
// SlashCommand enum
// ─────────────────────────────────────────────────────────────────────────────

/// A parsed slash command from user input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Help,
    Status,
    Compact,
    Model { model: Option<String> },
    Permissions { mode: Option<String> },
    Config { section: Option<String> },
    Memory,
    Clear { confirm: bool },
    Cost,
    Fork { name: Option<String> },
    Forks,
    Restore { fork_id: String },
    /// Compare two providers side-by-side on the same prompt.
    Compare { provider1: Option<String>, provider2: Option<String>, prompt: String },
    /// Show semantic cache stats, or clear the cache.
    Cache { subcommand: Option<String> },
    Commit { message: Option<String> },
    Diff { staged: bool },
    Unknown(String),
}

impl SlashCommand {
    /// Parse a slash command from a raw user input string.
    pub fn parse(input: &str) -> Option<Self> {
        let input = input.trim();
        if !input.starts_with('/') { return None; }

        let without_slash = &input[1..];
        let (name, rest) = match without_slash.find(char::is_whitespace) {
            Some(pos) => (&without_slash[..pos], without_slash[pos..].trim()),
            None      => (without_slash, ""),
        };
        let arg = if rest.is_empty() { None } else { Some(rest) };

        let cmd = match name.to_lowercase().as_str() {
            "help" | "h"            => SlashCommand::Help,
            "status"                => SlashCommand::Status,
            "compact"               => SlashCommand::Compact,
            "model" | "m"           => SlashCommand::Model { model: arg.map(str::to_owned) },
            "permissions" | "perm"  => SlashCommand::Permissions { mode: arg.map(str::to_owned) },
            "config" | "cfg"        => SlashCommand::Config { section: arg.map(str::to_owned) },
            "memory" | "mem"        => SlashCommand::Memory,
            "clear" | "c"           => {
                let confirm = arg
                    .map(|a| matches!(a.to_lowercase().as_str(), "--yes" | "-y" | "yes"))
                    .unwrap_or(false);
                SlashCommand::Clear { confirm }
            }
            "cost"    => SlashCommand::Cost,
            "fork"    => SlashCommand::Fork { name: arg.map(str::to_owned) },
            "forks"   => SlashCommand::Forks,
            "restore" => SlashCommand::Restore { fork_id: arg.unwrap_or("").to_owned() },
            "compare" => {
                let rest_str = arg.unwrap_or("").trim().to_owned();
                let (p1, p2, prompt) = parse_compare_args(&rest_str);
                SlashCommand::Compare { provider1: p1, provider2: p2, prompt }
            }
            "cache" => SlashCommand::Cache {
                subcommand: arg.map(|a| a.trim().to_lowercase()),
            },
            "commit" => SlashCommand::Commit { message: arg.map(str::to_owned) },
            "diff" => {
                let staged = arg
                    .map(|a| matches!(a.to_lowercase().as_str(), "--staged" | "--cached" | "staged" | "cached"))
                    .unwrap_or(false);
                SlashCommand::Diff { staged }
            }
            other => SlashCommand::Unknown(other.to_owned()),
        };
        Some(cmd)
    }

    /// All registered command names.
    pub fn all_commands() -> Vec<&'static str> {
        vec![
            "help", "status", "compact", "model", "permissions", "config",
            "memory", "clear", "cost", "fork", "forks", "restore", "compare", "cache",
            "commit", "diff",
        ]
    }

    /// One-line description for a command variant.
    pub fn help_text(&self) -> &'static str {
        match self {
            SlashCommand::Help              => "Show all available commands",
            SlashCommand::Status            => "Show session statistics (turns, tokens, estimated cost)",
            SlashCommand::Compact           => "Force compaction of the current session context",
            SlashCommand::Model { .. }      => "Show or change the active language model",
            SlashCommand::Permissions { .. }=> "Show or change the current permission mode",
            SlashCommand::Config { .. }     => "Display configuration, optionally for a named section",
            SlashCommand::Memory            => "Show memory and context window usage",
            SlashCommand::Clear { .. }      => "Clear the current conversation",
            SlashCommand::Cost              => "Show a cost breakdown for the current session",
            SlashCommand::Fork { .. }       => "Fork the current session",
            SlashCommand::Forks             => "List all session forks",
            SlashCommand::Restore { .. }    => "Restore the session to a previous fork point",
            SlashCommand::Compare { .. }    => "Send the same prompt to two providers and compare",
            SlashCommand::Cache { .. }      => "Show semantic cache stats; '/cache clear' to wipe",
            SlashCommand::Commit { .. }     => "Stage all changes and create a git commit",
            SlashCommand::Diff { .. }       => "Show the current git diff (--staged for index diff)",
            SlashCommand::Unknown(_)        => "Unknown command",
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_compare_args
// ─────────────────────────────────────────────────────────────────────────────

const KNOWN_PROVIDERS: &[&str] = &[
    "openai", "ollama", "anthropic", "gemini", "groq", "deepseek", "mistral",
];

fn looks_like_provider(s: &str) -> bool {
    KNOWN_PROVIDERS.contains(&s.to_lowercase().as_str())
}

/// Split `/compare [p1] [p2] <prompt>` into its components.
fn parse_compare_args(rest: &str) -> (Option<String>, Option<String>, String) {
    if rest.starts_with('"') {
        return (None, None, rest.trim_matches('"').to_owned());
    }
    let parts: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
    match parts.as_slice() {
        [] => (None, None, String::new()),
        [single] => (None, None, single.trim_matches('"').to_owned()),
        [a, b] => {
            if looks_like_provider(a) {
                (Some((*a).to_owned()), None, b.trim_matches('"').to_owned())
            } else {
                (None, None, format!("{} {}", a, b.trim_matches('"')))
            }
        }
        [a, b, c] => {
            if looks_like_provider(a) && looks_like_provider(b) {
                (Some((*a).to_owned()), Some((*b).to_owned()), c.trim_matches('"').to_owned())
            } else if looks_like_provider(a) {
                (Some((*a).to_owned()), None, format!("{} {}", b, c.trim_matches('"')))
            } else {
                (None, None, format!("{} {} {}", a, b, c.trim_matches('"')))
            }
        }
        _ => unreachable!("splitn(3) produces at most 3 parts"),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Registry
// ─────────────────────────────────────────────────────────────────────────────

pub struct SlashCommandEntry {
    pub name:        &'static str,
    pub description: &'static str,
    pub usage:       &'static str,
    pub aliases:     Vec<&'static str>,
}

pub struct SlashCommandRegistry {
    commands: Vec<SlashCommandEntry>,
}

impl Default for SlashCommandRegistry {
    fn default() -> Self { Self::new() }
}

impl SlashCommandRegistry {
    pub fn new() -> Self {
        let commands = vec![
            SlashCommandEntry { name: "help",        description: "Show all commands",                       usage: "/help [command]",             aliases: vec!["h"] },
            SlashCommandEntry { name: "status",      description: "Show session statistics",                 usage: "/status",                     aliases: vec![] },
            SlashCommandEntry { name: "compact",     description: "Force context compaction",                usage: "/compact",                    aliases: vec![] },
            SlashCommandEntry { name: "model",       description: "Show or change the active model",         usage: "/model [name]",               aliases: vec!["m"] },
            SlashCommandEntry { name: "permissions", description: "Show or change permission mode",          usage: "/permissions [mode]",         aliases: vec!["perm"] },
            SlashCommandEntry { name: "config",      description: "Display configuration",                   usage: "/config [section]",           aliases: vec!["cfg"] },
            SlashCommandEntry { name: "memory",      description: "Show context window usage",               usage: "/memory",                     aliases: vec!["mem"] },
            SlashCommandEntry { name: "clear",       description: "Clear the conversation",                  usage: "/clear [--yes]",              aliases: vec!["c"] },
            SlashCommandEntry { name: "cost",        description: "Show cost breakdown",                     usage: "/cost",                       aliases: vec![] },
            SlashCommandEntry { name: "fork",        description: "Fork the current session",                usage: "/fork [name]",                aliases: vec![] },
            SlashCommandEntry { name: "forks",       description: "List all session forks",                  usage: "/forks",                      aliases: vec![] },
            SlashCommandEntry { name: "restore",     description: "Restore to a fork point",                 usage: "/restore <id>",               aliases: vec![] },
            SlashCommandEntry { name: "compare",     description: "Compare two providers side-by-side",      usage: "/compare [p1] [p2] <prompt>", aliases: vec![] },
            SlashCommandEntry { name: "cache",       description: "Show semantic cache stats / clear",       usage: "/cache [clear]",              aliases: vec![] },
            SlashCommandEntry { name: "commit", description: "Stage all & commit (auto-message if omitted)", usage: "/commit [message]", aliases: vec![] },
            SlashCommandEntry { name: "diff",   description: "Show git diff of current changes",              usage: "/diff [--staged]",  aliases: vec![] },
        ];
        Self { commands }
    }

    pub fn commands(&self) -> &[SlashCommandEntry] { &self.commands }

    pub fn find(&self, name: &str) -> Option<&SlashCommandEntry> {
        let needle = name.trim_start_matches('/').to_lowercase();
        self.commands.iter().find(|e| {
            e.name.eq_ignore_ascii_case(&needle)
                || e.aliases.iter().any(|a| a.eq_ignore_ascii_case(&needle))
        })
    }

    pub fn completions_for(&self, partial: &str) -> Vec<String> {
        let needle = partial.trim_start_matches('/').to_lowercase();
        self.commands
            .iter()
            .filter(|e| e.name.starts_with(needle.as_str()))
            .map(|e| format!("/{}", e.name))
            .collect()
    }

    pub fn format_help(&self) -> String {
        let mut out = String::from("Available commands:\n\n");
        for entry in &self.commands {
            let aliases = if entry.aliases.is_empty() {
                String::new()
            } else {
                format!(
                    "  (aliases: {})",
                    entry.aliases.iter().map(|a| format!("/{a}")).collect::<Vec<_>>().join(", ")
                )
            };
            out.push_str(&format!(
                "  {:<32} {}{}\n",
                entry.usage, entry.description, aliases
            ));
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SlashCompleter
// ─────────────────────────────────────────────────────────────────────────────

pub struct SlashCompleter {
    registry: SlashCommandRegistry,
}

impl Default for SlashCompleter {
    fn default() -> Self { Self::new() }
}

impl SlashCompleter {
    pub fn new() -> Self { Self { registry: SlashCommandRegistry::new() } }

    pub fn complete(&self, partial: &str) -> Vec<String> {
        if !partial.starts_with('/') { return vec![]; }
        self.registry.completions_for(partial)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_help() {
        assert_eq!(SlashCommand::parse("/help"), Some(SlashCommand::Help));
    }

    #[test]
    fn parse_model_with_arg() {
        assert_eq!(
            SlashCommand::parse("/model gpt-4o"),
            Some(SlashCommand::Model { model: Some("gpt-4o".into()) })
        );
    }

    #[test]
    fn parse_model_no_arg() {
        assert_eq!(
            SlashCommand::parse("/model"),
            Some(SlashCommand::Model { model: None })
        );
    }

    #[test]
    fn parse_clear_no_confirm() {
        assert_eq!(
            SlashCommand::parse("/clear"),
            Some(SlashCommand::Clear { confirm: false })
        );
    }

    #[test]
    fn parse_clear_with_confirm() {
        assert_eq!(
            SlashCommand::parse("/clear --yes"),
            Some(SlashCommand::Clear { confirm: true })
        );
    }

    #[test]
    fn parse_unknown() {
        assert!(matches!(SlashCommand::parse("/foobar"), Some(SlashCommand::Unknown(_))));
    }

    #[test]
    fn parse_non_slash_returns_none() {
        assert_eq!(SlashCommand::parse("hello"), None);
    }

    #[test]
    fn all_commands_count() {
        assert_eq!(SlashCommand::all_commands().len(), 16);
    }

    #[test]
    fn parse_compare_prompt_only() {
        assert_eq!(
            SlashCommand::parse("/compare What is Rust?"),
            Some(SlashCommand::Compare {
                provider1: None,
                provider2: None,
                prompt: "What is Rust?".into(),
            })
        );
    }

    #[test]
    fn parse_compare_two_providers() {
        assert_eq!(
            SlashCommand::parse("/compare openai ollama Hello world"),
            Some(SlashCommand::Compare {
                provider1: Some("openai".into()),
                provider2: Some("ollama".into()),
                prompt: "Hello world".into(),
            })
        );
    }

    #[test]
    fn parse_cache_no_arg() {
        assert_eq!(
            SlashCommand::parse("/cache"),
            Some(SlashCommand::Cache { subcommand: None })
        );
    }

    #[test]
    fn parse_cache_clear() {
        assert_eq!(
            SlashCommand::parse("/cache clear"),
            Some(SlashCommand::Cache { subcommand: Some("clear".into()) })
        );
    }

    #[test]
    fn help_text_all_variants() {
        let variants = vec![
            SlashCommand::Help,
            SlashCommand::Status,
            SlashCommand::Compact,
            SlashCommand::Model { model: None },
            SlashCommand::Permissions { mode: None },
            SlashCommand::Config { section: None },
            SlashCommand::Memory,
            SlashCommand::Clear { confirm: false },
            SlashCommand::Cost,
            SlashCommand::Fork { name: None },
            SlashCommand::Forks,
            SlashCommand::Restore { fork_id: "1".into() },
            SlashCommand::Compare { provider1: None, provider2: None, prompt: "t".into() },
            SlashCommand::Cache { subcommand: None },
            SlashCommand::Commit { message: None },
            SlashCommand::Diff { staged: false },
            SlashCommand::Unknown("xyz".into()),
        ];
        for v in &variants {
            assert!(!v.help_text().is_empty(), "help_text() empty for {:?}", v);
        }
    }
}
