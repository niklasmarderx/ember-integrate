//! Chat command implementation for Ember CLI.
//!
//! Supports:
//! - Simple one-shot chat
//! - Interactive REPL with slash commands
//! - Agent mode (with tools)
//! - Session persistence (~/.ember/sessions/)
//! - Semantic response caching (`/cache`, >0.92 similarity = hit)
//! - Side-by-side provider comparison (`/compare`)

use crate::commands::slash::{SlashCommand, SlashCommandRegistry};
use crate::config::AppConfig;
use anyhow::{Context, Result};
use colored::Colorize;
use ember_core::usage_tracker::SessionUsageTracker;
use ember_llm::{CompletionRequest, LLMProvider, Message, OllamaProvider, OpenAIProvider, TokenUsage};
use ember_storage::semantic_cache::{CacheContext, SemanticCache, SemanticCacheBuilder};
use ember_tools::{FilesystemTool, ShellTool, ToolRegistry, WebTool};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tracing::{debug, warn};

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

const CACHE_SIMILARITY_THRESHOLD: f32 = 0.92;
const MAX_TOOL_ITERATIONS: usize = 10;
const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

// ─────────────────────────────────────────────────────────────────────────────
// Session persistence
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Serialize, Deserialize)]
pub struct PersistedSession {
    pub id: String,
    pub provider: String,
    pub model: String,
    pub created_at: String,
    pub updated_at: String,
    pub messages: Vec<PersistedMessage>,
    pub turn_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl PersistedMessage {
    fn from_message(msg: &Message) -> Self {
        let role = format!("{:?}", msg.role).to_lowercase();
        Self { role, content: msg.content.clone(), tool_call_id: msg.tool_call_id.clone() }
    }
    fn to_message(&self) -> Message {
        match self.role.as_str() {
            "system"    => Message::system(&self.content),
            "user"      => Message::user(&self.content),
            "assistant" => Message::assistant(&self.content),
            "tool"      => Message::tool_result(
                self.tool_call_id.as_deref().unwrap_or("unknown"),
                &self.content,
            ),
            _           => Message::user(&self.content),
        }
    }
}

fn sessions_dir() -> Result<std::path::PathBuf> {
    let home = dirs::home_dir().context("Cannot determine home directory")?;
    let dir = home.join(".ember").join("sessions");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn new_session_id() -> String {
    use std::time::SystemTime;
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    format!("{:08x}", nanos ^ std::process::id())
}

fn save_session(session: &PersistedSession) -> Result<()> {
    let dir = sessions_dir()?;
    let path = dir.join(format!("{}.json", session.id));
    std::fs::write(path, serde_json::to_string_pretty(session)?)?;
    Ok(())
}

pub fn load_session(id: &str) -> Result<PersistedSession> {
    let dir = sessions_dir()?;
    let path = dir.join(format!("{}.json", id));
    let json = std::fs::read_to_string(&path)
        .with_context(|| format!("Session '{}' not found", id))?;
    Ok(serde_json::from_str(&json)?)
}

pub fn latest_session_id() -> Option<String> {
    let dir = sessions_dir().ok()?;
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort_by_key(|e| {
        e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    });
    entries.last().and_then(|e| e.path().file_stem()?.to_str().map(str::to_owned))
}

fn now_iso8601() -> String {
    use std::time::SystemTime;
    let secs = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (y, mo, d, h, mi, s) = seconds_to_ymd_hms(secs);
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, mo, d, h, mi, s)
}

fn seconds_to_ymd_hms(mut s: u64) -> (u32, u32, u32, u32, u32, u32) {
    let sec = (s % 60) as u32; s /= 60;
    let min = (s % 60) as u32; s /= 60;
    let hour = (s % 24) as u32; s /= 24;
    let mut days = s as u32;
    let mut y = 1970u32;
    loop {
        let dy = if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 { 366 } else { 365 };
        if days < dy { break; }
        days -= dy; y += 1;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let mdays = [31u32, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut mo = 0u32;
    for md in &mdays { if days < *md { break; } days -= md; mo += 1; }
    (y, mo + 1, days + 1, hour, min, sec)
}

// ─────────────────────────────────────────────────────────────────────────────
// Response stats + progress spinner
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Default)]
struct ResponseStats { tokens: usize, duration: Duration }

impl ResponseStats {
    fn format(&self) -> String {
        let tps = if self.duration.as_secs_f64() > 0.0 {
            self.tokens as f64 / self.duration.as_secs_f64()
        } else { 0.0 };
        format!("[{} tokens, {:.1}s, {:.1} tok/s]", self.tokens, self.duration.as_secs_f64(), tps)
    }
}

struct ProgressIndicator {
    message: String,
    stop_tx: Option<mpsc::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl ProgressIndicator {
    fn new(message: &str) -> Self {
        Self { message: message.to_owned(), stop_tx: None, handle: None }
    }
    fn start(&mut self) {
        let (tx, mut rx) = mpsc::channel::<()>(1);
        self.stop_tx = Some(tx);
        let message = self.message.clone();
        let handle = tokio::spawn(async move {
            let mut frame = 0usize;
            let start = Instant::now();
            loop {
                tokio::select! {
                    _ = rx.recv() => {
                        print!("\r{}\r", " ".repeat(60));
                        let _ = io::stdout().flush();
                        break;
                    }
                    _ = tokio::time::sleep(Duration::from_millis(80)) => {
                        let elapsed = start.elapsed().as_secs();
                        let spinner = SPINNER_FRAMES[frame % SPINNER_FRAMES.len()];
                        print!("\r{} {} {} ({}s)",
                            spinner.bright_cyan(),
                            message.bright_yellow(),
                            ".".repeat((frame / 3) % 4).dimmed(),
                            elapsed);
                        let _ = io::stdout().flush();
                        frame += 1;
                    }
                }
            }
        });
        self.handle = Some(handle);
    }
    async fn stop(&mut self) {
        if let Some(tx) = self.stop_tx.take() { let _ = tx.send(()).await; }
        if let Some(h) = self.handle.take() { let _ = h.await; }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Provider factory
// ─────────────────────────────────────────────────────────────────────────────

pub fn create_provider(config: &AppConfig, provider_name: &str) -> Result<Arc<dyn LLMProvider>> {
    match provider_name {
        "ollama" => {
            let p = OllamaProvider::new()
                .with_base_url(&config.provider.ollama.url)
                .with_default_model(&config.provider.ollama.model);
            Ok(Arc::new(p))
        }
        _ => {
            let api_key = config.provider.openai.api_key.clone()
                .or_else(|| std::env::var("OPENAI_API_KEY").ok())
                .context("OpenAI API key not found. Set OPENAI_API_KEY.")?;
            let mut p = OpenAIProvider::new(api_key)
                .with_default_model(&config.provider.openai.model);
            if let Some(ref url) = config.provider.openai.base_url {
                p = p.with_base_url(url);
            }
            Ok(Arc::new(p))
        }
    }
}

fn default_model_for(config: &AppConfig, provider_name: &str) -> String {
    match provider_name {
        "ollama" => config.provider.ollama.model.clone(),
        _        => config.provider.openai.model.clone(),
    }
}

fn create_tool_registry(tool_names: &[String]) -> Result<ToolRegistry> {
    let mut registry = ToolRegistry::new();
    for name in tool_names {
        match name.to_lowercase().as_str() {
            "shell"             => registry.register(ShellTool::new()),
            "filesystem" | "fs" => registry.register(FilesystemTool::new()),
            "web" | "http"      => registry.register(WebTool::new()),
            other => eprintln!(
                "{} Unknown tool '{}', skipping. Available: shell, filesystem, web",
                "[warn]".bright_yellow(), other
            ),
        }
    }
    if registry.is_empty() {
        anyhow::bail!("No valid tools registered. Available: shell, filesystem, web");
    }
    Ok(registry)
}

// ─────────────────────────────────────────────────────────────────────────────
// Semantic cache helpers
// ─────────────────────────────────────────────────────────────────────────────

fn new_semantic_cache() -> SemanticCache {
    SemanticCacheBuilder::new()
        .similarity_threshold(CACHE_SIMILARITY_THRESHOLD)
        .context_aware(true)
        .build()
}

fn build_cache_ctx(system_prompt: &str, model: &str, temperature: f32) -> CacheContext {
    CacheContext {
        system_prompt: Some(system_prompt.to_owned()),
        model: Some(model.to_owned()),
        temperature: Some(temperature),
        ..Default::default()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Feature 1: /compare — side-by-side provider comparison
// ─────────────────────────────────────────────────────────────────────────────

async fn run_compare(
    config: &AppConfig,
    current_provider: &str,
    current_model: &str,
    temperature: f32,
    p1_name: Option<&str>,
    p2_name: Option<&str>,
    prompt: &str,
) -> Result<()> {
    if prompt.trim().is_empty() {
        eprintln!("{} Usage: /compare [provider1] [provider2] <prompt>", "[error]".bright_red());
        return Ok(());
    }

    let name1 = p1_name.unwrap_or(current_provider);
    let name2 = p2_name.unwrap_or_else(|| if name1 == "ollama" { "openai" } else { "ollama" });

    let model1 = if name1 == current_provider {
        current_model.to_owned()
    } else {
        default_model_for(config, name1)
    };
    let model2 = default_model_for(config, name2);

    let prov1 = match create_provider(config, name1) {
        Ok(p) => p,
        Err(e) => { eprintln!("{} '{}' unavailable: {}", "[error]".bright_red(), name1, e); return Ok(()); }
    };
    let prov2 = match create_provider(config, name2) {
        Ok(p) => p,
        Err(e) => { eprintln!("{} '{}' unavailable: {}", "[error]".bright_red(), name2, e); return Ok(()); }
    };

    println!();
    println!(
        "{} {} ({}) vs {} ({})",
        "[compare]".bright_magenta().bold(),
        name1.bright_blue(), model1.dimmed(),
        name2.bright_blue(), model2.dimmed(),
    );
    println!("  Prompt: {}", prompt.bright_white());
    println!();

    let req1 = CompletionRequest::new(&model1)
        .with_message(Message::user(prompt))
        .with_temperature(temperature);
    let req2 = CompletionRequest::new(&model2)
        .with_message(Message::user(prompt))
        .with_temperature(temperature);

    // Concurrent requests via tokio::join!
    let start = Instant::now();
    let (res1, res2) = tokio::join!(prov1.complete(req1), prov2.complete(req2));
    let elapsed = start.elapsed();

    let content1 = res1.map(|r| r.content).unwrap_or_else(|e| format!("[error: {}]", e));
    let content2 = res2.map(|r| r.content).unwrap_or_else(|e| format!("[error: {}]", e));

    let divider = "─".repeat(60);
    println!("{}", divider.dimmed());
    println!("{} {} ({})", "[1]".bright_cyan().bold(), name1.bright_blue(), model1.dimmed());
    println!("{}", divider.dimmed());
    println!("{}", content1);
    println!();
    println!("{}", divider.dimmed());
    println!("{} {} ({})", "[2]".bright_cyan().bold(), name2.bright_blue(), model2.dimmed());
    println!("{}", divider.dimmed());
    println!("{}", content2);
    println!();
    println!("  {} Round-trip: {:.1}s", "⏱".dimmed(), elapsed.as_secs_f64());
    println!();

    print!(
        "{} Keep which response? ({}/{}/{}) ",
        "[compare]".bright_magenta(),
        "1".bright_cyan(), "2".bright_cyan(), "n".dimmed()
    );
    io::stdout().flush()?;
    let choice = read_line()?;
    match choice.trim() {
        "1" => println!("{} Keeping [1] from {}.", "[compare]".bright_magenta(), name1.bright_blue()),
        "2" => println!("{} Keeping [2] from {}.", "[compare]".bright_magenta(), name2.bright_blue()),
        _   => println!("{} Neither response kept.", "[compare]".bright_magenta()),
    }
    println!();
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Feature 2: /cache — show stats or clear
// ─────────────────────────────────────────────────────────────────────────────

fn show_cache(cache: &SemanticCache, subcommand: Option<&str>) {
    match subcommand {
        Some("clear") => {
            cache.clear();
            println!("{} Semantic cache cleared.", "[cache]".bright_cyan().bold());
        }
        _ => {
            let s = cache.stats();
            let total = s.hits + s.misses;
            println!();
            println!("{}", "Semantic Cache Stats:".bright_yellow().bold());
            println!("  Entries:        {}", cache.len().to_string().bright_green());
            println!("  Hits:           {}", s.hits.to_string().bright_green());
            println!("  Misses:         {}", s.misses.to_string().bright_yellow());
            println!(
                "  Hit rate:       {:.1}%",
                if total > 0 { s.hit_rate * 100.0 } else { 0.0 }
            );
            println!("  Avg similarity: {:.3}", s.average_similarity);
            println!("  Tokens saved:   {}", s.tokens_saved.to_string().bright_green());
            println!("  Est. savings:   ${:.4}", s.estimated_savings_usd);
            println!();
            println!("  Use {} to wipe all entries.", "/cache clear".bright_cyan());
            println!();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Slash command outcome
// ─────────────────────────────────────────────────────────────────────────────

enum SlashOutcome {
    Continue,
    Exit,
    SwitchModel(String),
    RunCompare { provider1: Option<String>, provider2: Option<String>, prompt: String },
    HandleCache { subcommand: Option<String> },
}

fn handle_slash(
    cmd: &SlashCommand,
    history: &[Message],
    tracker: &SessionUsageTracker,
    current_model: &str,
    registry: Option<&ToolRegistry>,
    git_repo_path: Option<&str>,
) -> SlashOutcome {
    match cmd {
        SlashCommand::Help => {
            let reg = SlashCommandRegistry::new();
            println!();
            print!("{}", reg.format_help());
            println!("{}", "Tips:".bright_yellow().bold());
            println!("  - Ctrl+C to cancel, exit/quit to leave");
            println!("  - /compare [p1] [p2] <prompt>  side-by-side provider comparison");
            println!("  - /cache [clear]               semantic response cache");
            println!();
            SlashOutcome::Continue
        }

        SlashCommand::Status => {
            let turns = history
                .iter()
                .filter(|m| matches!(m.role, ember_llm::Role::User))
                .count();
            let (inp, out) = tracker.total_tokens();
            println!();
            println!("{}", "Session Status:".bright_yellow().bold());
            println!("  Turns:         {}", turns.to_string().bright_green());
            println!("  Input tokens:  {}", inp.to_string().bright_green());
            println!("  Output tokens: {}", out.to_string().bright_green());
            println!("  Model:         {}", current_model.bright_blue());
            println!();
            SlashOutcome::Continue
        }

        SlashCommand::Cost => {
            let cost = tracker.total_cost();
            println!();
            println!("{}", "Cost Summary:".bright_yellow().bold());
            println!("  {}", tracker.format_summary().bright_green());
            println!("  Input:  ${:.4}", cost.input_cost_usd);
            println!("  Output: ${:.4}", cost.output_cost_usd);
            println!("  Total:  ${:.4}", cost.total_cost_usd());
            println!();
            SlashOutcome::Continue
        }

        SlashCommand::Model { model } => match model {
            None => {
                println!("Current model: {} (use /model <name> to switch)", current_model.bright_green());
                SlashOutcome::Continue
            }
            Some(m) => {
                println!("{} Switching to {}", "[ember]".bright_yellow(), m.bright_green());
                SlashOutcome::SwitchModel(m.clone())
            }
        },

        SlashCommand::Memory => {
            let approx: usize = history.iter().map(|m| (m.content.len() + 3) / 4).sum();
            println!();
            println!("{}", "Context Window:".bright_yellow().bold());
            println!("  Messages: {}", history.len().to_string().bright_green());
            println!("  ~Tokens:  {} (estimate)", approx.to_string().bright_green());
            println!();
            SlashOutcome::Continue
        }

        SlashCommand::Clear { confirm } => {
            if *confirm {
                println!("{}", "Conversation cleared.".bright_yellow());
            } else {
                print!("{} Clear history? ({}/{}) ", "[confirm]".bright_yellow(), "y".bright_green(), "n".bright_red());
                let _ = io::stdout().flush();
                let mut line = String::new();
                let _ = io::stdin().read_line(&mut line);
                if matches!(line.trim().to_lowercase().as_str(), "y" | "yes") {
                    println!("{}", "Conversation cleared.".bright_yellow());
                }
            }
            SlashOutcome::Continue
        }

        SlashCommand::Config { .. } => {
            println!("{}", "Run 'ember config show' for full configuration.".dimmed());
            SlashOutcome::Continue
        }
        SlashCommand::Compact => {
            println!("{}", "Context compaction not available in CLI mode.".dimmed());
            SlashOutcome::Continue
        }
        SlashCommand::Permissions { .. } => {
            println!("{}", "Permission management not available in CLI mode.".dimmed());
            SlashOutcome::Continue
        }
        SlashCommand::Fork { name } => {
            println!("{} Fork '{}' — requires TUI mode.", "[info]".bright_blue(), name.as_deref().unwrap_or("unnamed"));
            SlashOutcome::Continue
        }
        SlashCommand::Forks => {
            println!("{}", "Session forks require TUI mode.".dimmed());
            SlashOutcome::Continue
        }
        SlashCommand::Restore { fork_id } => {
            println!("{} Restore '{}' — requires TUI mode.", "[info]".bright_blue(), fork_id);
            SlashOutcome::Continue
        }

        // ── New commands ─────────────────────────────────────────────────
        SlashCommand::Compare { provider1, provider2, prompt } => SlashOutcome::RunCompare {
            provider1: provider1.clone(),
            provider2: provider2.clone(),
            prompt: prompt.clone(),
        },

        SlashCommand::Cache { subcommand } => SlashOutcome::HandleCache {
            subcommand: subcommand.clone(),
        },


        // -- Git /commit and /diff --
        SlashCommand::Commit { message } => {
            let repo = git_repo_path.map(std::path::Path::new);
            let msg = message.clone().unwrap_or_else(|| "chore(ember): manual commit via /commit".to_owned());
            println!("{} Committing: {}", "[git]".bright_yellow(), msg.bright_cyan());
            let result = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(async {
                    let git = ember_tools::GitTool::new();
                    let _ = git.add(&["-A"], repo).await;
                    git.commit(&msg, repo).await
                })
            });
            match result {
                Ok(out) => println!("{}", out.trim().bright_green()),
                Err(e)  => println!("{} {}", "[git error]".bright_red(), e),
            }
            SlashOutcome::Continue
        }
        SlashCommand::Diff { staged } => {
            let repo = git_repo_path.map(std::path::Path::new);
            let result = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(async {
                    ember_tools::GitTool::new().diff(*staged, None, repo).await
                })
            });
            match result {
                Ok(diff) if diff.trim().is_empty() => println!("{}", "No changes.".dimmed()),
                Ok(diff) => println!("{}", diff),
                Err(e)   => println!("{} {}", "[git error]".bright_red(), e),
            }
            SlashOutcome::Continue
        }
        SlashCommand::Unknown(name) => {
            match name.as_str() {
                "tools" => {
                    if let Some(reg) = registry {
                        println!();
                        println!("{}", "Available Tools:".bright_yellow().bold());
                        for tool in reg.tool_definitions() {
                            println!("  {} — {}", tool.name.bright_cyan(), tool.description);
                        }
                        println!();
                    } else {
                        println!("{}", "No tools enabled.".dimmed());
                    }
                }
                "history" => print_history(history),
                "exit" | "quit" | "q" => return SlashOutcome::Exit,
                _ => println!(
                    "{} Unknown command '{}'. Type /help.",
                    "[warn]".bright_yellow(), name.bright_red()
                ),
            }
            SlashOutcome::Continue
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub async fn run(
    config: AppConfig,
    message: Option<String>,
    provider: Option<String>,
    model: Option<String>,
    system: Option<String>,
    temperature: Option<f32>,
    streaming: bool,
    tools: Option<Vec<String>>,
    continue_last: bool,
) -> Result<()> {
    let provider_name = provider.unwrap_or_else(|| config.provider.default.clone());
    let model_name    = model.unwrap_or_else(|| default_model_for(&config, &provider_name));
    let system_prompt = system.unwrap_or_else(|| config.agent.system_prompt.clone());
    let temp          = temperature.unwrap_or(config.agent.temperature);
    let llm_provider  = create_provider(&config, &provider_name)?;

    let resume_session: Option<PersistedSession> = if continue_last {
        latest_session_id().and_then(|id| load_session(&id).ok())
    } else {
        None
    };

    if let Some(ref tool_names) = tools {
        let registry = create_tool_registry(tool_names)?;
        if let Some(msg) = message {
            agent_one_shot(llm_provider, &model_name, &system_prompt, temp, &msg, registry).await?;
        } else {
            agent_interactive(
                &config, llm_provider, &model_name, &system_prompt,
                temp, streaming, registry, resume_session,
            ).await?;
        }
    } else if let Some(msg) = message {
        one_shot_chat(llm_provider, &model_name, &system_prompt, temp, &msg, streaming).await?;
    } else {
        interactive_chat(
            &config, llm_provider, &model_name, &system_prompt,
            temp, streaming, resume_session,
        ).await?;
    }
    Ok(())
}

pub async fn run_task(config: AppConfig, task: String, model: Option<String>) -> Result<()> {
    let provider_name = config.provider.default.clone();
    let model_name    = model.unwrap_or_else(|| default_model_for(&config, &provider_name));
    let system_prompt = format!("{}\n\nTask execution mode.", config.agent.system_prompt);
    let llm_provider  = create_provider(&config, &provider_name)?;
    one_shot_chat(llm_provider, &model_name, &system_prompt, config.agent.temperature, &task, true).await
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent one-shot
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_one_shot(
    provider: Arc<dyn LLMProvider>,
    model: &str,
    system_prompt: &str,
    temperature: f32,
    message: &str,
    registry: ToolRegistry,
) -> Result<()> {
    println!(
        "{} Agent mode — {} tool(s): {}",
        "[ember]".bright_yellow(),
        registry.len(),
        registry.tool_names().join(", ").bright_cyan()
    );
    println!();

    let tools = registry.llm_tool_definitions();
    let mut history = vec![Message::system(system_prompt), Message::user(message)];

    for iteration in 0..MAX_TOOL_ITERATIONS {
        debug!("Tool iteration {}", iteration + 1);
        let mut req = CompletionRequest::new(model).with_temperature(temperature);
        for msg in &history { req = req.with_message(msg.clone()); }
        req = req.with_tools(tools.clone());

        let response = provider.complete(req).await.context("LLM request failed")?;

        if !response.tool_calls.is_empty() {
            let mut asst = Message::assistant(&response.content);
            asst.tool_calls = response.tool_calls.clone();
            history.push(asst);
            for call in &response.tool_calls {
                println!(
                    "{} {} ({})",
                    "[tool]".bright_magenta(),
                    call.name.bright_cyan(),
                    truncate_json(&call.arguments, 50).dimmed()
                );
                match registry.execute_tool_call(call).await {
                    Ok(r) => {
                        let p = truncate_str(&r.output, 100);
                        if r.success { println!("{} {}", "[ok]".bright_green(), p); }
                        else         { println!("{} {}", "[fail]".bright_red(), p); }
                        history.push(Message::tool_result(&call.id, &r.output));
                    }
                    Err(e) => {
                        let msg = format!("Tool error: {}", e);
                        println!("{} {}", "[error]".bright_red(), &msg);
                        history.push(Message::tool_result(&call.id, &msg));
                    }
                }
            }
            continue;
        }

        println!("{}", response.content);
        return Ok(());
    }

    eprintln!("{} Max tool iterations reached.", "[warn]".bright_yellow());
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent interactive REPL
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_interactive(
    config: &AppConfig,
    provider: Arc<dyn LLMProvider>,
    model: &str,
    system_prompt: &str,
    temperature: f32,
    _streaming: bool,
    registry: ToolRegistry,
    resume: Option<PersistedSession>,
) -> Result<()> {
    println!(
        "{} {} agent mode", "[ember]".bright_yellow(), "Ember".bright_yellow().bold()
    );
    println!("   Using {} with {}", provider.name().bright_blue(), model.bright_green());
    println!("   {} tool(s): {}", registry.len(), registry.tool_names().join(", ").bright_cyan());
    println!("   Type {} to exit, {} for help", "exit".bright_red(), "/help".bright_cyan());
    println!();

    let tools = registry.llm_tool_definitions();
    let (session_id, mut history) = match resume {
        Some(ref s) => (s.id.clone(), s.messages.iter().map(|m| m.to_message()).collect()),
        None        => (new_session_id(), vec![Message::system(system_prompt)]),
    };
    let mut active_model = model.to_owned();
    let mut tracker      = SessionUsageTracker::new(&active_model);
    let sem_cache        = new_semantic_cache();
    let git_repo_path_buf: Option<String> = config.git.repo_path.clone();
    let git_repo_path: Option<&str> = git_repo_path_buf.as_deref();

    loop {
        print!("{} ", "You:".bright_green().bold());
        io::stdout().flush()?;
        let raw = read_line()?;
        let input = raw.trim();
        if input.is_empty() { continue; }

        if input.starts_with('/') {
            if let Some(cmd) = SlashCommand::parse(input) {
                match handle_slash(&cmd, &history, &tracker, &active_model, Some(&registry), git_repo_path) {
                    SlashOutcome::Exit => { println!("{}", "Goodbye!".bright_yellow()); break; }
                    SlashOutcome::SwitchModel(m) => {
                        active_model = m;
                        tracker = SessionUsageTracker::new(&active_model);
                    }
                    SlashOutcome::RunCompare { provider1, provider2, prompt } => {
                        run_compare(config, provider.name(), &active_model, temperature,
                            provider1.as_deref(), provider2.as_deref(), &prompt).await?;
                    }
                    SlashOutcome::HandleCache { subcommand } => {
                        show_cache(&sem_cache, subcommand.as_deref());
                    }
                    SlashOutcome::Continue => {
                        if matches!(cmd, SlashCommand::Clear { .. }) {
                            history = vec![Message::system(system_prompt)];
                        }
                    }
                }
            }
            continue;
        }

        if matches!(input, "exit" | "quit") { println!("{}", "Goodbye!".bright_yellow()); break; }

        // Semantic cache lookup
        let cache_ctx = build_cache_ctx(system_prompt, &active_model, temperature);
        if let Some(hit) = sem_cache.get(input, &cache_ctx) {
            print!("{} ", "Ember:".bright_blue().bold());
            println!("{} {}", hit.response, format!("(cached {:.0}%)", hit.similarity * 100.0).dimmed());
            history.push(Message::user(input));
            history.push(Message::assistant(&hit.response));
            println!();
            persist_session(&session_id, provider.name(), &active_model, &history);
            continue;
        }

        history.push(Message::user(input));
        let mut final_response = String::new();

        for iteration in 0..MAX_TOOL_ITERATIONS {
            debug!("Interactive tool iteration {}", iteration + 1);
            let mut req = CompletionRequest::new(&active_model).with_temperature(temperature);
            for msg in &history { req = req.with_message(msg.clone()); }
            req = req.with_tools(tools.clone());

            if iteration == 0 { print!("{} ", "Ember:".bright_blue().bold()); io::stdout().flush()?; }

            let response = match provider.complete(req).await {
                Ok(r) => r,
                Err(e) => { println!("{}", format!("Error: {}", e).bright_red()); break; }
            };
            tracker.record_turn(response.usage.clone());

            if !response.tool_calls.is_empty() {
                if iteration == 0 { println!(); }
                let mut asst = Message::assistant(&response.content);
                asst.tool_calls = response.tool_calls.clone();
                history.push(asst);
                for call in &response.tool_calls {
                    println!("  {} {} ({})", "[tool]".bright_magenta(), call.name.bright_cyan(),
                        truncate_json(&call.arguments, 40).dimmed());
                    match registry.execute_tool_call(call).await {
                        Ok(r) => {
                            let p = truncate_str(&r.output, 80);
                            if r.success { println!("  {} {}", "[ok]".bright_green(), p.dimmed()); }
                            else         { println!("  {} {}", "[fail]".bright_red(), p); }
                            history.push(Message::tool_result(&call.id, &r.output));
                        }
                        Err(e) => {
                            let msg = format!("Tool error: {}", e);
                            println!("  {} {}", "[error]".bright_red(), &msg);
                            history.push(Message::tool_result(&call.id, &msg));
                        }
                    }
                }
                continue;
            }

            let content = &response.content;
            if iteration == 0 { println!("{}", content); }
            else { print!("{} ", "Ember:".bright_blue().bold()); println!("{}", content); }
            final_response = content.clone();
            history.push(Message::assistant(content));
            break;
        }

        if !final_response.is_empty() {
            if let Err(e) = sem_cache.put(input, &final_response, &cache_ctx, &active_model) {
                debug!("Cache put failed: {}", e);
            }
        }

        println!();
        persist_session(&session_id, provider.name(), &active_model, &history);
    }
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// One-shot chat
// ─────────────────────────────────────────────────────────────────────────────

async fn one_shot_chat(
    provider: Arc<dyn LLMProvider>,
    model: &str,
    system_prompt: &str,
    temperature: f32,
    message: &str,
    streaming: bool,
) -> Result<()> {
    let request = CompletionRequest::new(model)
        .with_message(Message::system(system_prompt))
        .with_message(Message::user(message))
        .with_temperature(temperature);

    println!(
        "{} Using {} with {}",
        "[ember]".bright_yellow(), provider.name().bright_blue(), model.bright_green()
    );
    println!();

    if streaming {
        let mut progress = ProgressIndicator::new("Thinking");
        progress.start();
        let stream_res = provider.complete_stream(request).await;
        progress.stop().await;

        let mut stream = stream_res.context("Failed to start streaming")?;
        let start = Instant::now();
        let mut token_count = 0usize;

        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    if let Some(content) = chunk.content {
                        print!("{}", content);
                        io::stdout().flush()?;
                        token_count += (content.len() + 3) / 4;
                    }
                    if chunk.done { break; }
                }
                Err(e) => { eprintln!("\n{} Stream error: {}", "[error]".bright_red(), e); break; }
            }
        }
        println!();
        println!("{}", ResponseStats { tokens: token_count, duration: start.elapsed() }.format().dimmed());
    } else {
        let start = Instant::now();
        let response = provider.complete(request).await.context("LLM request failed")?;
        let token_count = (response.content.len() + 3) / 4;
        println!("{}", response.content);
        println!("{}", ResponseStats { tokens: token_count, duration: start.elapsed() }.format().dimmed());
    }

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Interactive chat REPL
// ─────────────────────────────────────────────────────────────────────────────

async fn interactive_chat(
    config: &AppConfig,
    provider: Arc<dyn LLMProvider>,
    model: &str,
    system_prompt: &str,
    temperature: f32,
    streaming: bool,
    resume: Option<PersistedSession>,
) -> Result<()> {
    println!(
        "{} {} interactive mode",
        "[ember]".bright_yellow(), "Ember".bright_yellow().bold()
    );
    println!("   Using {} with {}", provider.name().bright_blue(), model.bright_green());
    println!("   Type {} to exit, {} for help", "exit".bright_red(), "/help".bright_cyan());
    if streaming { println!("   {} enabled", "Streaming".bright_green()); }
    println!();

    let (session_id, mut history) = match resume {
        Some(ref s) => (s.id.clone(), s.messages.iter().map(|m| m.to_message()).collect()),
        None        => (new_session_id(), vec![Message::system(system_prompt)]),
    };
    let mut active_model = model.to_owned();
    let mut tracker      = SessionUsageTracker::new(&active_model);
    let sem_cache        = new_semantic_cache();

    loop {
        print!("{} ", "You:".bright_green().bold());
        io::stdout().flush()?;
        let raw = read_line()?;
        let input = raw.trim();
        if input.is_empty() { continue; }

        if input.starts_with('/') {
            if let Some(cmd) = SlashCommand::parse(input) {
                match handle_slash(&cmd, &history, &tracker, &active_model, None, None) {
                    SlashOutcome::Exit => { println!("{}", "Goodbye!".bright_yellow()); break; }
                    SlashOutcome::SwitchModel(m) => {
                        active_model = m;
                        tracker = SessionUsageTracker::new(&active_model);
                    }
                    SlashOutcome::RunCompare { provider1, provider2, prompt } => {
                        run_compare(config, provider.name(), &active_model, temperature,
                            provider1.as_deref(), provider2.as_deref(), &prompt).await?;
                    }
                    SlashOutcome::HandleCache { subcommand } => {
                        show_cache(&sem_cache, subcommand.as_deref());
                    }
                    SlashOutcome::Continue => {
                        if matches!(cmd, SlashCommand::Clear { .. }) {
                            history = vec![Message::system(system_prompt)];
                        }
                    }
                }
            }
            continue;
        }

        if matches!(input, "exit" | "quit") { println!("{}", "Goodbye!".bright_yellow()); break; }

        // Semantic cache lookup
        let cache_ctx = build_cache_ctx(system_prompt, &active_model, temperature);
        if let Some(hit) = sem_cache.get(input, &cache_ctx) {
            print!("{} ", "Ember:".bright_blue().bold());
            println!("{} {}", hit.response, format!("(cached {:.0}%)", hit.similarity * 100.0).dimmed());
            history.push(Message::user(input));
            history.push(Message::assistant(&hit.response));
            println!();
            persist_session(&session_id, provider.name(), &active_model, &history);
            continue;
        }

        history.push(Message::user(input));

        let mut req = CompletionRequest::new(&active_model).with_temperature(temperature);
        for msg in &history { req = req.with_message(msg.clone()); }

        print!("{} ", "Ember:".bright_blue().bold());
        io::stdout().flush()?;

        if streaming {
            match provider.complete_stream(req).await {
                Ok(mut stream) => {
                    let mut full = String::new();
                    while let Some(chunk_res) = stream.next().await {
                        match chunk_res {
                            Ok(chunk) => {
                                if let Some(content) = chunk.content {
                                    print!("{}", content);
                                    io::stdout().flush()?;
                                    full.push_str(&content);
                                }
                                if chunk.done { break; }
                            }
                            Err(e) => { eprintln!("\n{} Stream error: {}", "[error]".bright_red(), e); break; }
                        }
                    }
                    println!();
                    if !full.is_empty() {
                        if let Err(e) = sem_cache.put(input, &full, &cache_ctx, &active_model) {
                            debug!("Cache put failed: {}", e);
                        }
                        let approx_in  = history.iter().map(|m| (m.content.len() + 3) / 4).sum::<usize>();
                        let approx_out = (full.len() + 3) / 4;
                        tracker.record_turn(TokenUsage::new(approx_in as u32, approx_out as u32));
                        history.push(Message::assistant(&full));
                    }
                }
                Err(e) => println!("{}", format!("Error: {}", e).bright_red()),
            }
        } else {
            match provider.complete(req).await {
                Ok(response) => {
                    println!("{}", response.content);
                    if let Err(e) = sem_cache.put(input, &response.content, &cache_ctx, &active_model) {
                        debug!("Cache put failed: {}", e);
                    }
                    tracker.record_turn(response.usage.clone());
                    history.push(Message::assistant(&response.content));
                }
                Err(e) => println!("{}", format!("Error: {}", e).bright_red()),
            }
        }

        println!();
        persist_session(&session_id, provider.name(), &active_model, &history);
    }
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn persist_session(session_id: &str, provider_name: &str, model: &str, history: &[Message]) {
    let turn_count = history
        .iter()
        .filter(|m| matches!(m.role, ember_llm::Role::User))
        .count();
    let session = PersistedSession {
        id: session_id.to_owned(),
        provider: provider_name.to_owned(),
        model: model.to_owned(),
        created_at: now_iso8601(),
        updated_at: now_iso8601(),
        messages: history.iter().map(PersistedMessage::from_message).collect(),
        turn_count,
    };
    if let Err(e) = save_session(&session) {
        warn!("Could not save session: {}", e);
    }
}

fn read_line() -> Result<String> {
    let mut s = String::new();
    io::stdin().read_line(&mut s)?;
    Ok(s)
}

fn print_history(history: &[Message]) {
    if history.len() <= 1 {
        println!("{}", "No conversation history.".bright_yellow());
        return;
    }
    println!();
    println!("{}", "Conversation History:".bright_yellow().bold());
    let mut turn = 0;
    for msg in history.iter().skip(1) {
        match msg.role {
            ember_llm::Role::User => {
                turn += 1;
                println!("{}. {}: {}", turn, "You".bright_green(), msg.content);
            }
            ember_llm::Role::Assistant => {
                let preview: String = msg.content.chars().take(100).collect();
                let suffix = if msg.content.len() > 100 { "..." } else { "" };
                println!("   {}: {}{}", "Ember".bright_blue(), preview, suffix);
            }
            _ => {}
        }
    }
    println!();
}

fn truncate_str(s: &str, max: usize) -> String {
    if s.len() <= max { s.to_owned() }
    else { format!("{}...", &s[..max.saturating_sub(3)]) }
}

fn truncate_json(v: &serde_json::Value, max: usize) -> String {
    truncate_str(&v.to_string(), max)
}