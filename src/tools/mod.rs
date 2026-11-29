//! Built-in tools. Each declares a JSON Schema and runs on typed input.

mod bash;
mod edit;
mod read;
mod write;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde_json::Value;

use crate::model::ToolSpec;

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    /// One-line description of a call, e.g. `bash(ls -la)`.
    fn summary(&self, input: &Value) -> String;
    /// Extra detail shown when asking for permission (e.g. an edit diff).
    fn preview(&self, _input: &Value) -> Option<String> {
        None
    }
    /// Whether the call has side effects that need user approval.
    fn needs_confirmation(&self) -> bool;
    /// Run the call. `Err` becomes an error tool result the model can react to.
    async fn run(&self, input: Value) -> Result<String>;
}

/// All built-in tools, confined to `root` (a canonical path).
pub fn all(root: &Path) -> Vec<Box<dyn Tool>> {
    let root = root.to_path_buf();
    vec![
        Box::new(read::Read { root: root.clone() }),
        Box::new(write::Write { root: root.clone() }),
        Box::new(edit::Edit { root: root.clone() }),
        Box::new(bash::Bash { root }),
    ]
}

/// Resolve `path` against `root`, rejecting anything outside it (including via `..` or symlinks).
fn resolve(root: &Path, path: &str) -> Result<PathBuf> {
    let joined = root.join(path);
    // Canonicalize the deepest existing ancestor so not-yet-created files can be checked too.
    let mut base = joined.as_path();
    let mut tail = Vec::new();
    while base.symlink_metadata().is_err() {
        let name = base
            .file_name()
            .with_context(|| format!("invalid path: {path}"))?;
        tail.push(name.to_owned());
        base = base
            .parent()
            .with_context(|| format!("invalid path: {path}"))?;
    }
    let mut resolved = base
        .canonicalize()
        .with_context(|| format!("cannot resolve {path}"))?;
    resolved.extend(tail.iter().rev());
    if !resolved.starts_with(root) {
        bail!("{path} is outside the working directory");
    }
    Ok(resolved)
}

fn str_field<'a>(input: &'a Value, key: &str) -> &'a str {
    input[key].as_str().unwrap_or_default()
}

/// Keep the head and tail of long output, e.g. "abc…[5 chars omitted]…xyz".
fn truncate_middle(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let half = max_chars / 2;
    let head: String = s.chars().take(half).collect();
    let tail: String = s.chars().skip(total - half).collect();
    format!("{head}\n…[{} chars omitted]…\n{tail}", total - 2 * half)
}

#[cfg(test)]
pub(crate) fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("otto-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.canonicalize().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_allows_inside_and_new_files() {
        let root = temp_dir("resolve-ok");
        std::fs::write(root.join("a.txt"), "").unwrap();
        assert_eq!(resolve(&root, "a.txt").unwrap(), root.join("a.txt"));
        assert_eq!(
            resolve(&root, "new/dir/b.txt").unwrap(),
            root.join("new/dir/b.txt")
        );
        assert_eq!(
            resolve(&root, &root.join("a.txt").to_string_lossy()).unwrap(),
            root.join("a.txt")
        );
    }

    #[test]
    fn resolve_rejects_escapes() {
        let root = temp_dir("resolve-bad");
        assert!(resolve(&root, "../x").is_err());
        assert!(resolve(&root, "missing/../../x").is_err());
        assert!(resolve(&root, "/etc/passwd").is_err());
        std::os::unix::fs::symlink("/etc", root.join("link")).unwrap();
        assert!(resolve(&root, "link/passwd").is_err());
        std::os::unix::fs::symlink("/nonexistent-otto", root.join("dangling")).unwrap();
        assert!(resolve(&root, "dangling").is_err());
    }

    #[test]
    fn truncates_on_char_boundaries() {
        assert_eq!(truncate_middle("short", 10), "short");
        assert_eq!(truncate_middle("ééééé", 2), "é\n…[3 chars omitted]…\né");
    }
}
