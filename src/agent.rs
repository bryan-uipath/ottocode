//! The agent loop: send history, stream the reply, run requested tools, repeat.

use std::collections::HashSet;

use anyhow::Result;
use serde_json::Value;

use crate::model::{Block, Message, Request, Role, StopReason, ToolSpec};
use crate::pricing;
use crate::provider::Provider;
use crate::render::{self, Approval, RefusalChoice, StreamRenderer};
use crate::session::Session;
use crate::tools::Tool;

pub struct Agent {
    provider: Box<dyn Provider>,
    tools: Vec<Box<dyn Tool>>,
    specs: Vec<ToolSpec>,
    system: String,
    messages: Vec<Message>,
    /// Where messages are persisted; `None` keeps them in memory only.
    session: Option<Session>,
    /// Skip permission prompts entirely.
    yolo: bool,
    /// Tools the user approved for the rest of the session.
    always_allow: HashSet<String>,
    /// Estimated spend this process, in USD.
    session_cost: f64,
}

impl Agent {
    pub fn new(
        provider: Box<dyn Provider>,
        tools: Vec<Box<dyn Tool>>,
        system: String,
        yolo: bool,
    ) -> Self {
        let specs = tools.iter().map(|t| t.spec()).collect();
        Self {
            provider,
            tools,
            specs,
            system,
            messages: Vec::new(),
            session: None,
            yolo,
            always_allow: HashSet::new(),
            session_cost: 0.0,
        }
    }

    /// Persist to `session`, continuing from `history` (empty for a new session).
    pub fn with_session(mut self, session: Session, history: Vec<Message>) -> Self {
        self.session = Some(session);
        self.messages = history;
        self
    }

    fn push(&mut self, message: Message) -> Result<()> {
        if let Some(session) = &mut self.session {
            session.append(&message)?;
        }
        self.messages.push(message);
        Ok(())
    }

    /// Run one user prompt until the model stops calling tools.
    pub async fn turn(&mut self, prompt: String) -> Result<()> {
        self.push(Message::user_text(prompt))?;
        loop {
            let req = Request {
                system: &self.system,
                messages: &self.messages,
                tools: &self.specs,
            };
            let mut renderer = StreamRenderer::default();
            let mut turn = self
                .provider
                .stream(&req, &mut |d| renderer.delta(d))
                .await?;
            renderer.finish();
            let cost = pricing::cost(self.provider.model(), &turn.usage);
            self.session_cost += cost.unwrap_or_default();
            render::usage(&turn.usage, cost, self.session_cost);
            match turn.stop {
                // Refused output is never kept as history; the user decides what's next.
                StopReason::Refusal(detail) => match render::refusal(detail.as_deref()) {
                    RefusalChoice::Retry => continue,
                    RefusalChoice::Switch(model) => {
                        self.provider.set_model(model);
                        continue;
                    }
                    RefusalChoice::Discard => return Ok(()),
                },
                // Tool calls cut off by max_tokens are incomplete; keep the rest.
                StopReason::MaxTokens => {
                    turn.message
                        .content
                        .retain(|b| !matches!(b, Block::ToolUse { .. }));
                    if !turn.message.content.is_empty() {
                        self.push(turn.message)?;
                    }
                    render::notice("[stopped: max tokens]");
                    return Ok(());
                }
                _ => {}
            }
            let calls: Vec<(String, String, Value)> = turn
                .message
                .content
                .iter()
                .filter_map(|b| match b {
                    Block::ToolUse { id, name, input } => {
                        Some((id.clone(), name.clone(), input.clone()))
                    }
                    _ => None,
                })
                .collect();
            self.push(turn.message)?;
            if calls.is_empty() {
                return Ok(());
            }
            let (results, denied) = self.run_tools(calls).await;
            self.push(Message {
                role: Role::User,
                content: results,
            })?;
            // Hand control back so the user can redirect.
            if denied {
                return Ok(());
            }
        }
    }

    /// Run calls in order. Every call gets a result; after a denial the rest are skipped.
    async fn run_tools(&mut self, calls: Vec<(String, String, Value)>) -> (Vec<Block>, bool) {
        let mut results = Vec::new();
        let mut denied = false;
        for (id, name, input) in calls {
            let result = |content: String, is_error| Block::ToolResult {
                tool_use_id: id.clone(),
                content,
                is_error,
            };
            if denied {
                results.push(result(
                    "Skipped: an earlier tool call was denied.".into(),
                    true,
                ));
                continue;
            }
            let Some(tool) = self.tools.iter().find(|t| t.spec().name == name) else {
                results.push(result(format!("Unknown tool: {name}"), true));
                continue;
            };
            render::tool_call(&tool.summary(&input));
            if !self.yolo && tool.needs_confirmation() && !self.always_allow.contains(&name) {
                if let Some(preview) = tool.preview(&input) {
                    render::preview(&preview);
                }
                match render::confirm() {
                    Approval::Yes => {}
                    Approval::Always => {
                        self.always_allow.insert(name.clone());
                    }
                    Approval::No => {
                        denied = true;
                        results.push(result("The user denied this tool call.".into(), true));
                        continue;
                    }
                }
            }
            let (content, is_error) = match tool.run(input).await {
                Ok(out) => (out, false),
                Err(e) => (format!("Error: {e:#}"), true),
            };
            render::tool_result(&content, is_error);
            results.push(result(content, is_error));
        }
        (results, denied)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use serde_json::json;

    use super::*;
    use crate::model::{Delta, Turn, Usage};

    /// Replays scripted turns.
    struct Scripted {
        turns: Mutex<Vec<Turn>>,
    }

    #[async_trait]
    impl Provider for Scripted {
        fn model(&self) -> &str {
            "scripted"
        }

        fn set_model(&mut self, _model: String) {}

        async fn stream(
            &self,
            _req: &Request<'_>,
            _on_delta: &mut (dyn FnMut(Delta) + Send),
        ) -> Result<Turn> {
            Ok(self.turns.lock().unwrap().remove(0))
        }
    }

    fn assistant(content: Vec<Block>, stop: StopReason) -> Turn {
        Turn {
            message: Message {
                role: Role::Assistant,
                content,
            },
            stop,
            usage: Usage::default(),
        }
    }

    #[tokio::test]
    async fn runs_tools_until_end_turn() {
        let root = crate::tools::temp_dir("agent");
        std::fs::write(root.join("f"), "hello").unwrap();
        let provider = Scripted {
            turns: Mutex::new(vec![
                assistant(
                    vec![Block::ToolUse {
                        id: "t1".into(),
                        name: "read".into(),
                        input: json!({"path": "f"}),
                    }],
                    StopReason::ToolUse,
                ),
                assistant(
                    vec![Block::Text {
                        text: "done".into(),
                    }],
                    StopReason::EndTurn,
                ),
            ]),
        };
        let mut agent = Agent::new(
            Box::new(provider),
            crate::tools::all(&root),
            String::new(),
            true,
        );
        agent.turn("go".into()).await.unwrap();
        assert_eq!(agent.messages.len(), 4);
        assert_eq!(
            agent.messages[2].content,
            vec![Block::ToolResult {
                tool_use_id: "t1".into(),
                content: "     1\thello\n".into(),
                is_error: false
            }]
        );
    }
}
