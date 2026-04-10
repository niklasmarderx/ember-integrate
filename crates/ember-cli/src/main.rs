//! Ember CLI entry point.

mod commands;
mod config;

use anyhow::Result;
use clap::{Parser, Subcommand};
use colored::Colorize;
use config::AppConfig;

#[derive(Parser, Debug)]
#[command(name = "ember", about = "Ember AI CLI", version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Direct chat message (no subcommand needed for quick queries).
    message: Option<String>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Interactive or one-shot chat with an AI model.
    Chat {
        /// Optional one-shot message; omit for interactive mode.
        message: Option<String>,
        /// LLM provider (openai, ollama).
        #[arg(long)]
        provider: Option<String>,
        /// Model name.
        #[arg(long, short)]
        model: Option<String>,
        /// Override system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Sampling temperature (0.0–2.0).
        #[arg(long, short)]
        temperature: Option<f32>,
        /// Enable streaming output.
        #[arg(long, short, default_value_t = true)]
        stream: bool,
        /// Comma-separated tools to enable (shell, filesystem, web).
        #[arg(long)]
        tools: Option<String>,
        /// Continue the most recent session.
        #[arg(long, short = 'c')]
        continue_last: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = AppConfig::default();

    match cli.command {
        Some(Command::Chat {
            message,
            provider,
            model,
            system,
            temperature,
            stream,
            tools,
            continue_last,
        }) => {
            let tool_list = tools.map(|t| {
                t.split(',').map(str::trim).map(str::to_owned).collect()
            });
            commands::chat::run(
                config, message, provider, model, system,
                temperature, stream, tool_list, continue_last,
            )
            .await?;
        }
        None => {
            if let Some(msg) = cli.message {
                commands::chat::run(
                    config, Some(msg), None, None, None, None, true, None, false,
                )
                .await?;
            } else {
                println!(
                    "{} Run 'ember chat' for interactive mode, or 'ember --help'.",
                    "[ember]".bright_yellow()
                );
            }
        }
    }
    Ok(())
}
