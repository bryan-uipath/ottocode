use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Result, bail};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Tool, str_field, truncate_middle};
use crate::model::ToolSpec;

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 600;
const MAX_OUTPUT_CHARS: usize = 30_000;

pub struct Bash {
    pub root: PathBuf,
}

#[derive(Deserialize)]
struct Input {
    command: String,
    timeout_secs: Option<u64>,
}

#[async_trait]
impl Tool for Bash {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".into(),
            description: "Run a shell command with bash in the working directory. Returns stdout, stderr and exit code. \
                          No stdin; avoid interactive commands."
                .into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command to run"},
                    "timeout_secs": {"type": "integer", "description": "Timeout in seconds (default 120, max 600)"},
                },
                "required": ["command"],
            }),
        }
    }

    fn summary(&self, input: &Value) -> String {
        format!("bash({})", str_field(input, "command"))
    }

    fn needs_confirmation(&self) -> bool {
        true
    }

    async fn run(&self, input: Value) -> Result<String> {
        let input: Input = serde_json::from_value(input)?;
        let secs = input
            .timeout_secs
            .unwrap_or(DEFAULT_TIMEOUT_SECS)
            .min(MAX_TIMEOUT_SECS);
        let child = tokio::process::Command::new("bash")
            .arg("-c")
            .arg(&input.command)
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true) // timeout drops the future, which kills the child
            .spawn()?;
        let Ok(out) =
            tokio::time::timeout(Duration::from_secs(secs), child.wait_with_output()).await
        else {
            bail!("command timed out after {secs}s");
        };
        let out = out?;
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.is_empty() {
            text.push_str("\n[stderr]\n");
            text.push_str(&stderr);
        }
        let code = out
            .status
            .code()
            .map_or("killed by signal".into(), |c| c.to_string());
        Ok(format!(
            "{}\n[exit code: {code}]",
            truncate_middle(text.trim_end(), MAX_OUTPUT_CHARS)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::temp_dir;

    #[tokio::test]
    async fn captures_output_and_exit_code() {
        let tool = Bash {
            root: temp_dir("bash"),
        };
        let out = tool
            .run(json!({"command": "echo hi; echo err >&2; exit 3"}))
            .await
            .unwrap();
        assert_eq!(out, "hi\n\n[stderr]\nerr\n[exit code: 3]");
    }

    #[tokio::test]
    async fn times_out() {
        let tool = Bash {
            root: temp_dir("bash-timeout"),
        };
        let err = tool
            .run(json!({"command": "sleep 5", "timeout_secs": 1}))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"));
    }
}
