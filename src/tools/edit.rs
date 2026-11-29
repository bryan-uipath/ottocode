use std::path::PathBuf;

use anyhow::{Result, bail};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, resolve, str_field};
use crate::model::ToolSpec;

pub struct Edit {
    pub root: PathBuf,
}

#[derive(Deserialize)]
struct Input {
    path: String,
    old_string: String,
    new_string: String,
}

#[async_trait]
impl Tool for Edit {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".into(),
            description: "Replace one exact occurrence of `old_string` with `new_string` in a file. \
                          `old_string` must match exactly once; include surrounding lines to make it unique."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to the working directory"},
                    "old_string": {"type": "string", "description": "Exact text to replace"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            }),
        }
    }

    fn summary(&self, input: &Value) -> String {
        format!("edit({})", str_field(input, "path"))
    }

    fn preview(&self, input: &Value) -> Option<String> {
        let diff = |prefix: &str, key: &str| {
            str_field(input, key)
                .lines()
                .map(|l| format!("{prefix} {l}\n"))
                .collect::<String>()
        };
        Some(diff("-", "old_string") + &diff("+", "new_string"))
    }

    fn needs_confirmation(&self) -> bool {
        true
    }

    async fn run(&self, input: Value) -> Result<String> {
        let input: Input = serde_json::from_value(input)?;
        if input.old_string.is_empty() {
            bail!("old_string must not be empty");
        }
        let path = resolve(&self.root, &input.path)?;
        let text = tokio::fs::read_to_string(&path).await?;
        match text.matches(&input.old_string).count() {
            0 => bail!("old_string not found in {}", input.path),
            1 => {}
            n => bail!(
                "old_string matches {n} times in {}; add context to make it unique",
                input.path
            ),
        }
        tokio::fs::write(
            &path,
            text.replacen(&input.old_string, &input.new_string, 1),
        )
        .await?;
        Ok(format!("Edited {}", input.path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::temp_dir;

    #[tokio::test]
    async fn requires_unique_match() {
        let root = temp_dir("edit");
        std::fs::write(root.join("f"), "a b a").unwrap();
        let tool = Edit { root: root.clone() };
        let edit = |old: &str| json!({"path": "f", "old_string": old, "new_string": "X"});
        assert!(
            tool.run(edit("a"))
                .await
                .unwrap_err()
                .to_string()
                .contains("2 times")
        );
        assert!(
            tool.run(edit("z"))
                .await
                .unwrap_err()
                .to_string()
                .contains("not found")
        );
        tool.run(edit("b")).await.unwrap();
        assert_eq!(std::fs::read_to_string(root.join("f")).unwrap(), "a X a");
    }
}
