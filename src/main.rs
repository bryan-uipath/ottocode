mod agent;
mod model;
mod pricing;
mod provider;
mod render;
mod session;
mod sse;
mod tools;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use rustyline::error::ReadlineError;

use agent::Agent;
use provider::Provider;
use provider::anthropic::{self, Anthropic};
use provider::openai::{self, OpenAi};
use session::Session;

#[derive(Parser)]
#[command(name = "otto", about = "A minimal coding agent")]
struct Args {
    /// Run a single prompt and exit.
    prompt: Option<String>,
    #[arg(long, value_enum, default_value_t = ProviderKind::Anthropic)]
    provider: ProviderKind,
    /// Model id (default: claude-opus-5-5 for anthropic, gpt-6.2-astra for openai).
    #[arg(long)]
    model: Option<String>,
    /// Reasoning effort, passed through to the provider.
    #[arg(long, default_value = "high")]
    effort: String,
    /// Run tools without asking for permission.
    #[arg(long)]
    yolo: bool,
    /// Resume a session by id (or part of it); with no value, the most recent.
    #[arg(long, value_name = "ID", num_args = 0..=1, default_missing_value = "")]
    resume: Option<String>,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProviderKind {
    Anthropic,
    Openai,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let cwd = std::env::current_dir()?.canonicalize()?;
    let (provider_name, default_model) = match args.provider {
        ProviderKind::Anthropic => ("anthropic", anthropic::DEFAULT_MODEL),
        ProviderKind::Openai => ("openai", openai::DEFAULT_MODEL),
    };
    let model = args.model.unwrap_or_else(|| default_model.into());
    let provider: Box<dyn Provider> = match args.provider {
        ProviderKind::Anthropic => Box::new(Anthropic::from_env(model.clone(), args.effort)?),
        ProviderKind::Openai => Box::new(OpenAi::from_env(model.clone(), args.effort)?),
    };
    let system = format!(
        "You are otto, a coding agent running in the user's terminal.\n\
         Working directory: {}\nPlatform: {}\n\
         Use the tools to inspect and change code; prefer `edit` over rewriting files. Be concise.",
        cwd.display(),
        std::env::consts::OS,
    );
    let sessions = session::default_dir()?;
    let (session, history) = match &args.resume {
        Some(query) => Session::resume(&sessions, query)?,
        None => (
            Session::create(&sessions, &cwd, provider_name, &model)?,
            Vec::new(),
        ),
    };
    if args.resume.is_some() {
        render::notice(&format!(
            "resumed {} ({} messages, {})",
            session.id,
            history.len(),
            session.path.display()
        ));
    }
    let mut agent =
        Agent::new(provider, tools::all(&cwd), system, args.yolo).with_session(session, history);

    if let Some(prompt) = args.prompt {
        return agent.turn(prompt).await;
    }
    let mut editor = rustyline::DefaultEditor::new()?;
    loop {
        match editor.readline("> ") {
            Ok(line) => {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if line == "/exit" || line == "/quit" {
                    break;
                }
                let _ = editor.add_history_entry(line);
                if let Err(e) = agent.turn(line.to_string()).await {
                    render::error(&e);
                }
            }
            Err(ReadlineError::Interrupted | ReadlineError::Eof) => break,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
