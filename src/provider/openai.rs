//! OpenAI Responses API adapter (`POST /v1/responses`, streaming, stateless).

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::{Value, json};

use super::{Provider, http_client, send};
use crate::model::{Block, Delta, Message, Request, Role, StopReason, Turn, Usage};
use crate::sse;

const API_URL: &str = "https://api.openai.com/v1/responses";
const PROVIDER: &str = "openai";
pub const DEFAULT_MODEL: &str = "gpt-6.2-astra";

pub struct OpenAi {
    http: reqwest::Client,
    api_key: String,
    model: String,
    effort: String,
}

impl OpenAi {
    pub fn from_env(model: String, effort: String) -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY").context("OPENAI_API_KEY is not set")?;
        Ok(Self {
            http: http_client()?,
            api_key,
            model,
            effort,
        })
    }

    fn body(&self, req: &Request) -> Value {
        json!({
            "model": self.model,
            "instructions": req.system,
            "input": to_wire(req.messages),
            "tools": req.tools.iter().map(|t| json!({
                "type": "function", "name": t.name, "description": t.description,
                "parameters": t.schema, "strict": false,
            })).collect::<Vec<_>>(),
            "stream": true,
            // Stateless: the full history is resent each turn, so reasoning must come
            // back as encrypted items for us to persist and replay.
            "store": false,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": self.effort, "summary": "auto"},
        })
    }
}

#[async_trait]
impl Provider for OpenAi {
    fn model(&self) -> &str {
        &self.model
    }

    fn set_model(&mut self, model: String) {
        self.model = model;
    }

    async fn stream(
        &self,
        req: &Request<'_>,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Turn> {
        let builder = self
            .http
            .post(API_URL)
            .bearer_auth(&self.api_key)
            .json(&self.body(req));
        let resp = send(builder).await?;
        let mut asm = Assembler::default();
        sse::for_each_event(resp, |ev| asm.on_event(&ev, on_delta)).await?;
        asm.finish()
    }
}

/// Convert neutral messages to a Responses `input` item list.
fn to_wire(messages: &[Message]) -> Vec<Value> {
    let mut out = Vec::new();
    for m in messages {
        for block in &m.content {
            match (m.role, block) {
                (Role::User, Block::Text { text }) => {
                    out.push(json!({"role": "user", "content": [{"type": "input_text", "text": text}]}));
                }
                (Role::Assistant, Block::Text { text }) => out.push(json!({
                    "type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                })),
                (_, Block::Thinking { provider, raw, .. } | Block::Opaque { provider, raw }) if provider == PROVIDER => {
                    out.push(raw.clone());
                }
                // Another provider's reasoning state is meaningless here.
                (_, Block::Thinking { .. } | Block::Opaque { .. }) => {}
                (_, Block::ToolUse { id, name, input }) => out.push(json!({
                    "type": "function_call", "call_id": id, "name": name, "arguments": input.to_string(),
                })),
                (_, Block::ToolResult { tool_use_id, content, is_error }) => out.push(json!({
                    "type": "function_call_output", "call_id": tool_use_id,
                    "output": if *is_error { format!("Error: {content}") } else { content.clone() },
                })),
            }
        }
    }
    out
}

/// Rebuilds the response from stream events: deltas for display, finished items for history.
#[derive(Default)]
struct Assembler {
    /// Finished output items keyed by `output_index`.
    items: Vec<(u64, Value)>,
    /// Final `response` object from `response.completed` / `response.incomplete`.
    response: Option<Value>,
    /// (output_index, summary_index) of the last reasoning summary delta.
    last_summary: Option<(u64, u64)>,
}

impl Assembler {
    fn on_event(&mut self, ev: &Value, on_delta: &mut dyn FnMut(Delta)) -> Result<()> {
        let delta = || ev["delta"].as_str().unwrap_or_default().to_string();
        match ev["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" | "response.refusal.delta" => {
                on_delta(Delta::Text(delta()))
            }
            "response.reasoning_summary_text.delta" => {
                // Separate summary parts with a blank line.
                let part = (
                    ev["output_index"].as_u64().unwrap_or(0),
                    ev["summary_index"].as_u64().unwrap_or(0),
                );
                if self.last_summary.is_some_and(|p| p != part) {
                    on_delta(Delta::Thinking("\n\n".into()));
                }
                self.last_summary = Some(part);
                on_delta(Delta::Thinking(delta()));
            }
            "response.output_item.done" => {
                self.items
                    .push((ev["output_index"].as_u64().unwrap_or(0), ev["item"].clone()));
            }
            "response.completed" | "response.incomplete" => {
                self.response = Some(ev["response"].clone())
            }
            "response.failed" => bail!("response failed: {}", ev["response"]["error"]),
            "error" => bail!("stream error: {ev}"),
            _ => {}
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Turn> {
        let Some(response) = self.response else {
            bail!("stream ended before the response completed");
        };
        self.items.sort_by_key(|(i, _)| *i);
        let mut refused = false;
        let mut content = Vec::new();
        for (_, item) in self.items {
            let str_of = |k: &str| item[k].as_str().unwrap_or_default().to_string();
            match item["type"].as_str() {
                Some("message") => {
                    for part in item["content"].as_array().into_iter().flatten() {
                        match part["type"].as_str() {
                            Some("output_text") => content.push(Block::Text {
                                text: part["text"].as_str().unwrap_or_default().into(),
                            }),
                            Some("refusal") => {
                                refused = true;
                                content.push(Block::Text {
                                    text: part["refusal"].as_str().unwrap_or_default().into(),
                                });
                            }
                            _ => {}
                        }
                    }
                }
                Some("function_call") => content.push(Block::ToolUse {
                    id: str_of("call_id"),
                    name: str_of("name"),
                    // Null marks unparseable (e.g. truncated) arguments; the tool reports an error.
                    input: serde_json::from_str(&str_of("arguments")).unwrap_or(Value::Null),
                }),
                Some("reasoning") => {
                    let text = item["summary"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| s["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n\n");
                    content.push(Block::Thinking {
                        provider: PROVIDER.into(),
                        text,
                        raw: item,
                    });
                }
                _ => content.push(Block::Opaque {
                    provider: PROVIDER.into(),
                    raw: item,
                }),
            }
        }

        let has_calls = content.iter().any(|b| matches!(b, Block::ToolUse { .. }));
        let stop = match (
            response["status"].as_str(),
            response["incomplete_details"]["reason"].as_str(),
        ) {
            (Some("incomplete"), Some("max_output_tokens")) => StopReason::MaxTokens,
            (Some("incomplete"), Some("content_filter")) => {
                StopReason::Refusal(Some("content_filter".into()))
            }
            (Some("incomplete"), reason) => {
                StopReason::Other(reason.unwrap_or("incomplete").into())
            }
            _ if refused => StopReason::Refusal(None),
            _ if has_calls => StopReason::ToolUse,
            _ => StopReason::EndTurn,
        };

        // `input_tokens` includes cached tokens here; normalize to uncached.
        let u = &response["usage"];
        let cached = u["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        let usage = Usage {
            input_tokens: u["input_tokens"]
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(cached),
            output_tokens: u["output_tokens"].as_u64().unwrap_or(0),
            cache_read_tokens: cached,
            cache_write_tokens: 0,
        };
        Ok(Turn {
            message: Message {
                role: Role::Assistant,
                content,
            },
            stop,
            usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_reasoning_text_and_function_call() {
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "plan"}], "encrypted_content": "enc"});
        let events = [
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "pl"}),
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 1, "delta": "an"}),
            json!({"type": "response.output_text.delta", "output_index": 1, "delta": "Hi"}),
            // Out of order on purpose: items are sorted by output_index.
            json!({"type": "response.output_item.done", "output_index": 2, "item": {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "read", "arguments": "{\"path\":\"a\"}"}}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": reasoning}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hi"}]}}),
            json!({"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 80}, "output_tokens": 7}}}),
        ];
        let mut asm = Assembler::default();
        let mut deltas = Vec::new();
        for ev in &events {
            asm.on_event(ev, &mut |d| deltas.push(d)).unwrap();
        }
        let turn = asm.finish().unwrap();
        assert_eq!(turn.stop, StopReason::ToolUse);
        assert_eq!(
            turn.usage,
            Usage {
                input_tokens: 20,
                output_tokens: 7,
                cache_read_tokens: 80,
                cache_write_tokens: 0
            }
        );
        assert_eq!(
            turn.message.content,
            vec![
                Block::Thinking {
                    provider: "openai".into(),
                    text: "plan".into(),
                    raw: reasoning
                },
                Block::Text { text: "Hi".into() },
                Block::ToolUse {
                    id: "c1".into(),
                    name: "read".into(),
                    input: json!({"path": "a"})
                },
            ]
        );
        assert_eq!(
            deltas,
            vec![
                Delta::Thinking("pl".into()),
                Delta::Thinking("\n\n".into()),
                Delta::Thinking("an".into()),
                Delta::Text("Hi".into()),
            ]
        );
    }

    #[test]
    fn maps_incomplete_to_max_tokens() {
        let mut asm = Assembler::default();
        let ev = json!({"type": "response.incomplete", "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "usage": {}}});
        asm.on_event(&ev, &mut |_| {}).unwrap();
        assert_eq!(asm.finish().unwrap().stop, StopReason::MaxTokens);
    }

    #[test]
    fn to_wire_replays_own_reasoning_and_maps_tools() {
        let reasoning =
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
        let msgs = vec![
            Message::user_text("hi"),
            Message {
                role: Role::Assistant,
                content: vec![
                    Block::Thinking {
                        provider: "anthropic".into(),
                        text: "x".into(),
                        raw: json!({}),
                    },
                    Block::Thinking {
                        provider: "openai".into(),
                        text: String::new(),
                        raw: reasoning.clone(),
                    },
                    Block::ToolUse {
                        id: "c1".into(),
                        name: "bash".into(),
                        input: json!({"command": "ls"}),
                    },
                ],
            },
            Message {
                role: Role::User,
                content: vec![Block::ToolResult {
                    tool_use_id: "c1".into(),
                    content: "boom".into(),
                    is_error: true,
                }],
            },
        ];
        assert_eq!(
            to_wire(&msgs),
            vec![
                json!({"role": "user", "content": [{"type": "input_text", "text": "hi"}]}),
                reasoning,
                json!({"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}),
                json!({"type": "function_call_output", "call_id": "c1", "output": "Error: boom"}),
            ]
        );
    }
}
