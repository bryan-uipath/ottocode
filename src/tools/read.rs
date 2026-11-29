use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, resolve, str_field};
use crate::model::ToolSpec;

const DEFAULT_LIMIT: usize = 2000;
const MAX_LINE_CHARS: usize = 2000;

pub struct Read {
    pub root: PathBuf,
}

#[derive(Deserialize)]
struct Input {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[async_trait]
impl Tool for Read {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".into(),
            description: "Read a text file. Returns lines prefixed with 1-based line numbers."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "offset": {"type": "integer", "description": "1-based line to start at"},
                    "limit": {"type": "integer", "description": "Max lines to return (default 2000)"},
                },
                "required": ["path"],
            }),
        }
    }

    fn summary(&self, input: &Value) -> String {
        format!("read({})", str_field(input, "path"))
    }

    fn needs_confirmation(&self) -> bool {
        false
    }

    async fn run(&self, input: Value) -> Result<String> {
        let input: Input = serde_json::from_value(input)?;
        let bytes = tokio::fs::read(resolve(&self.root, &input.path)?).await?;
        let text = String::from_utf8_lossy(&bytes);
        let start = input.offset.unwrap_or(1).max(1) - 1;
        let limit = input.limit.unwrap_or(DEFAULT_LIMIT);
        let total = text.lines().count();
        let mut out = String::new();
        for (i, line) in text.lines().enumerate().skip(start).take(limit) {
            let line: String = line.chars().take(MAX_LINE_CHARS).collect();
            writeln!(out, "{:>6}\t{line}", i + 1)?;
        }
        if start + limit < total {
            writeln!(out, "… {} more lines", total - start - limit)?;
        }
        if out.is_empty() {
            out = format!("(no lines; file has {total} lines)");
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::temp_dir;

    #[tokio::test]
    async fn reads_with_offset_and_limit() {
        let root = temp_dir("read");
        std::fs::write(root.join("f"), "a\nb\nc\n").unwrap();
        let tool = Read { root };
        let out = tool
            .run(json!({"path": "f", "offset": 2, "limit": 1}))
            .await
            .unwrap();
        assert_eq!(out, "     2\tb\n… 1 more lines\n");
    }
}
