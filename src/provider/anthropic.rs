//! Anthropic Messages API adapter (`POST /v1/messages`, streaming).

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::{Value, json};

use super::{Provider, http_client, send};
use crate::model::{Block, Delta, Message, Request, Role, StopReason, Turn, Usage};
use crate::sse;

const API_URL: &str = "https://api.anthropic.com/v1/messages";
const API_VERSION: &str = "2026-10-21";
const PROVIDER: &str = "anthropic";
const MAX_TOKENS: u32 = 64_000;
pub const DEFAULT_MODEL: &str = "claude-opus-5-5";
/// Server-side refusal fallback (`fallbacks: "default"`); only these models accept it.
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const FALLBACK_MODELS: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
];

pub struct Anthropic {
    http: reqwest::Client,
    api_key: String,
    model: String,
    effort: String,
}

impl Anthropic {
    pub fn from_env(model: String, effort: String) -> Result<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY").context("ANTHROPIC_API_KEY is not set")?;
        Ok(Self {
            http: http_client()?,
            api_key,
            model,
            effort,
        })
    }

    fn uses_fallback(&self) -> bool {
        FALLBACK_MODELS.contains(&self.model.as_str())
    }

    fn body(&self, req: &Request) -> Value {
        let mut body = json!({
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "stream": true,
            "system": req.system,
            "messages": to_wire(req.messages),
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.effort},
            // Auto-cache the longest stable prefix (tools + system + history).
            "cache_control": {"type": "ephemeral"},
        });
        if !req.tools.is_empty() {
            body["tools"] = req
                .tools
                .iter()
                .map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.schema}))
                .collect();
        }
        if self.uses_fallback() {
            body["fallbacks"] = json!("default");
        }
        body
    }
}

#[async_trait]
impl Provider for Anthropic {
    fn model(&self) -> &str {
        &self.model
    }

    async fn stream(
        &self,
        req: &Request<'_>,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Turn> {
        let mut builder = self
            .http
            .post(API_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .json(&self.body(req));
        if self.uses_fallback() {
            builder = builder.header("anthropic-beta", FALLBACK_BETA);
        }
        let resp = send(builder).await?;
        let mut asm = Assembler::default();
        sse::for_each_event(resp, |ev| asm.on_event(&ev, on_delta)).await?;
        asm.finish()
    }
}

/// Convert neutral messages to Anthropic `messages`.
fn to_wire(messages: &[Message]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for m in messages {
        let content: Vec<Value> = m.content.iter().filter_map(block_to_wire).collect();
        if content.is_empty() {
            continue;
        }
        let role = match m.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        // Merge consecutive same-role messages, e.g. a prompt after a refused or interrupted turn.
        if let Some(last) = out.last_mut().filter(|l| l["role"] == role)
            && let Some(arr) = last["content"].as_array_mut()
        {
            arr.extend(content);
            continue;
        }
        out.push(json!({"role": role, "content": content}));
    }
    out
}

fn block_to_wire(block: &Block) -> Option<Value> {
    match block {
        Block::Text { text } if text.is_empty() => None,
        Block::Text { text } => Some(json!({"type": "text", "text": text})),
        Block::Thinking { provider, raw, .. } | Block::Opaque { provider, raw }
            if provider == PROVIDER =>
        {
            Some(raw.clone())
        }
        // Another provider's reasoning state is meaningless here.
        Block::Thinking { .. } | Block::Opaque { .. } => None,
        Block::ToolUse { id, name, input } => {
            Some(json!({"type": "tool_use", "id": id, "name": name, "input": input}))
        }
        Block::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => Some(json!({
            "type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": is_error,
        })),
    }
}

/// Rebuilds the response message from stream events.
#[derive(Default)]
struct Assembler {
    /// Raw content blocks plus accumulated tool-input JSON per block.
    blocks: Vec<(Value, String)>,
    stop: Option<String>,
    usage: Usage,
}

impl Assembler {
    fn on_event(&mut self, ev: &Value, on_delta: &mut dyn FnMut(Delta)) -> Result<()> {
        match ev["type"].as_str().unwrap_or_default() {
            "message_start" => self.update_usage(&ev["message"]["usage"]),
            "content_block_start" => self
                .blocks
                .push((ev["content_block"].clone(), String::new())),
            "content_block_delta" => {
                let Some((block, input_json)) = self.blocks.last_mut() else {
                    bail!("content_block_delta before content_block_start");
                };
                let d = &ev["delta"];
                let field = |k: &str| d[k].as_str().unwrap_or_default().to_string();
                match d["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        append(block, "text", &field("text"));
                        on_delta(Delta::Text(field("text")));
                    }
                    "thinking_delta" => {
                        append(block, "thinking", &field("thinking"));
                        on_delta(Delta::Thinking(field("thinking")));
                    }
                    "signature_delta" => append(block, "signature", &field("signature")),
                    "input_json_delta" => input_json.push_str(&field("partial_json")),
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(s) = ev["delta"]["stop_reason"].as_str() {
                    self.stop = Some(s.to_string());
                }
                self.update_usage(&ev["usage"]);
            }
            "error" => bail!("stream error: {}", ev["error"]),
            _ => {} // ping, content_block_stop, message_stop
        }
        Ok(())
    }

    /// Usage fields are cumulative; take the latest value of each.
    fn update_usage(&mut self, u: &Value) {
        let set = |dst: &mut u64, k: &str| {
            if let Some(v) = u[k].as_u64() {
                *dst = v;
            }
        };
        set(&mut self.usage.input_tokens, "input_tokens");
        set(&mut self.usage.output_tokens, "output_tokens");
        set(&mut self.usage.cache_read_tokens, "cache_read_input_tokens");
        set(
            &mut self.usage.cache_write_tokens,
            "cache_creation_input_tokens",
        );
    }

    fn finish(self) -> Result<Turn> {
        let stop = match self.stop.as_deref() {
            Some("end_turn" | "stop_sequence") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("refusal") => StopReason::Refusal,
            Some(other) => StopReason::Other(other.to_string()),
            None => bail!("stream ended without a stop_reason"),
        };
        // After a mid-output fallback, only text may be echoed from before the last
        // `fallback` block; the block itself must stay in place.
        let boundary = self
            .blocks
            .iter()
            .rposition(|(b, _)| b["type"] == "fallback");
        let content = self
            .blocks
            .into_iter()
            .enumerate()
            .filter_map(|(i, (raw, input_json))| {
                let str_of = |k: &str| raw[k].as_str().unwrap_or_default().to_string();
                match raw["type"].as_str() {
                    Some("text") => Some(Block::Text {
                        text: str_of("text"),
                    }),
                    _ if boundary.is_some_and(|b| i < b) => None,
                    Some("tool_use") => Some(Block::ToolUse {
                        id: str_of("id"),
                        name: str_of("name"),
                        // Null marks truncated input (max_tokens); the agent won't run it.
                        input: if input_json.is_empty() {
                            json!({})
                        } else {
                            serde_json::from_str(&input_json).unwrap_or(Value::Null)
                        },
                    }),
                    Some("thinking") => Some(Block::Thinking {
                        provider: PROVIDER.into(),
                        text: str_of("thinking"),
                        raw,
                    }),
                    _ => Some(Block::Opaque {
                        provider: PROVIDER.into(),
                        raw,
                    }),
                }
            })
            .collect();
        Ok(Turn {
            message: Message {
                role: Role::Assistant,
                content,
            },
            stop,
            usage: self.usage,
        })
    }
}

fn append(block: &mut Value, key: &str, s: &str) {
    match block.get_mut(key) {
        Some(Value::String(cur)) => cur.push_str(s),
        _ => block[key] = Value::String(s.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(events: &[Value]) -> (Turn, Vec<Delta>) {
        let mut asm = Assembler::default();
        let mut deltas = Vec::new();
        for ev in events {
            asm.on_event(ev, &mut |d| deltas.push(d)).unwrap();
        }
        (asm.finish().unwrap(), deltas)
    }

    #[test]
    fn assembles_thinking_text_and_tool_use() {
        let (turn, deltas) = run(&[
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi"}}),
            json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "read", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"a\"}"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}}),
        ]);
        assert_eq!(turn.stop, StopReason::ToolUse);
        assert_eq!(
            turn.usage,
            Usage {
                input_tokens: 10,
                output_tokens: 42,
                cache_read_tokens: 90,
                cache_write_tokens: 0
            }
        );
        assert_eq!(
            turn.message.content,
            vec![
                Block::Thinking {
                    provider: "anthropic".into(),
                    text: "hmm".into(),
                    raw: json!({"type": "thinking", "thinking": "hmm", "signature": "sig"}),
                },
                Block::Text { text: "Hi".into() },
                Block::ToolUse {
                    id: "t1".into(),
                    name: "read".into(),
                    input: json!({"path": "a"})
                },
            ]
        );
        assert_eq!(
            deltas,
            vec![Delta::Thinking("hmm".into()), Delta::Text("Hi".into())]
        );
    }

    #[test]
    fn drops_non_text_before_fallback_boundary() {
        let (turn, _) = run(&[
            json!({"type": "content_block_start", "content_block": {"type": "thinking", "thinking": "x", "signature": "s"}}),
            json!({"type": "content_block_start", "content_block": {"type": "text", "text": "partial"}}),
            json!({"type": "content_block_start", "content_block": {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}}),
            json!({"type": "content_block_start", "content_block": {"type": "text", "text": "done"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        ]);
        let types: Vec<_> = turn
            .message
            .content
            .iter()
            .map(|b| match b {
                Block::Text { text } => text.clone(),
                Block::Opaque { raw, .. } => raw["type"].as_str().unwrap().to_string(),
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(types, ["partial", "fallback", "done"]);
    }

    #[test]
    fn to_wire_replays_own_thinking_drops_foreign_and_merges_users() {
        let raw = json!({"type": "thinking", "thinking": "t", "signature": "s"});
        let msgs = vec![
            Message::user_text("a"),
            Message::user_text("b"),
            Message {
                role: Role::Assistant,
                content: vec![
                    Block::Thinking {
                        provider: "openai".into(),
                        text: "x".into(),
                        raw: json!({}),
                    },
                    Block::Thinking {
                        provider: "anthropic".into(),
                        text: "t".into(),
                        raw: raw.clone(),
                    },
                    Block::Text {
                        text: String::new(),
                    },
                ],
            },
        ];
        assert_eq!(
            to_wire(&msgs),
            vec![
                json!({"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}),
                json!({"role": "assistant", "content": [raw]}),
            ]
        );
    }
}
