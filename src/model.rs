//! Provider-neutral conversation types. Adapters in `provider/` translate these
//! to and from each API's wire format; everything else only sees these.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<Block>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Text {
        text: String,
    },
    /// Reasoning state. `raw` is the provider's original block/item, replayed
    /// verbatim to the same provider and dropped for others.
    Thinking {
        provider: String,
        text: String,
        raw: Value,
    },
    /// Provider-specific block round-tripped but not interpreted
    /// (e.g. Anthropic `redacted_thinking`).
    Opaque {
        provider: String,
        raw: Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        is_error: bool,
    },
}

impl Message {
    pub fn user_text(text: impl Into<String>) -> Self {
        Message {
            role: Role::User,
            content: vec![Block::Text { text: text.into() }],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool input.
    pub schema: Value,
}

pub struct Request<'a> {
    pub system: &'a str,
    pub messages: &'a [Message],
    pub tools: &'a [ToolSpec],
}

#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    /// Declined by the model or a safety classifier; detail when the API gives one.
    Refusal(Option<String>),
    Other(String),
}

/// Token usage for one model response. `input_tokens` excludes cached tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
}

/// One completed model response.
#[derive(Debug)]
pub struct Turn {
    pub message: Message,
    pub stop: StopReason,
    pub usage: Usage,
}

/// Incremental output for live rendering.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Text(String),
    Thinking(String),
}
