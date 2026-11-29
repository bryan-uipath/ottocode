use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, resolve, str_field};
use crate::model::ToolSpec;

pub struct Write {
    pub root: PathBuf,
}

#[derive(Deserialize)]
struct Input {
    path: String,
    content: String,
}

#[async_trait]
impl Tool for Write {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".into(),
            description: "Create or overwrite a file with the given content. Prefer `edit` for changes to existing files.".into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            }),
        }
    }

    fn summary(&self, input: &Value) -> String {
        let lines = str_field(input, "content").lines().count();
        format!("write({}, {lines} lines)", str_field(input, "path"))
    }

    fn preview(&self, input: &Value) -> Option<String> {
        // Full content: the user approves exactly what gets written.
        Some(str_field(input, "content").to_string())
    }

    fn needs_confirmation(&self) -> bool {
        true
    }

    async fn run(&self, input: Value) -> Result<String> {
        let input: Input = serde_json::from_value(input)?;
        let path = resolve(&self.root, &input.path)?;
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&path, &input.content).await?;
        Ok(format!(
            "Wrote {} bytes to {}",
            input.content.len(),
            input.path
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::temp_dir;

    #[tokio::test]
    async fn creates_parent_dirs() {
        let root = temp_dir("write");
        let tool = Write { root: root.clone() };
        tool.run(json!({"path": "a/b.txt", "content": "hi"}))
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a/b.txt")).unwrap(), "hi");
    }
}
