//! Append-only JSONL session log: a header line, then one line per message.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::model::Message;

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Record {
    Session {
        id: String,
        cwd: PathBuf,
        provider: String,
        model: String,
        created_at: DateTime<Utc>,
    },
    Message {
        id: String,
        parent_id: Option<String>,
        ts: DateTime<Utc>,
        message: Message,
    },
}

pub struct Session {
    pub id: String,
    pub path: PathBuf,
    file: File,
    last_id: Option<String>,
}

/// `~/.ottocode/sessions`
pub fn default_dir() -> Result<PathBuf> {
    let home = std::env::home_dir().context("cannot determine home directory")?;
    Ok(home.join(".ottocode").join("sessions"))
}

impl Session {
    pub fn create(dir: &Path, cwd: &Path, provider: &str, model: &str) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let id = uuid::Uuid::new_v4().to_string();
        let now = Utc::now();
        let path = dir.join(format!("{}-{id}.jsonl", now.format("%Y%m%dT%H%M%S")));
        let mut session = Self {
            id: id.clone(),
            file: open(&path)?,
            path,
            last_id: None,
        };
        session.write(&Record::Session {
            id,
            cwd: cwd.to_path_buf(),
            provider: provider.into(),
            model: model.into(),
            created_at: now,
        })?;
        Ok(session)
    }

    /// Reopen a session by id (or any unique part of its file name); an empty query picks the newest.
    pub fn resume(dir: &Path, query: &str) -> Result<(Self, Vec<Message>)> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("no sessions in {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
            .filter(|p| {
                p.file_name()
                    .is_some_and(|n| n.to_string_lossy().contains(query))
            })
            .collect();
        paths.sort(); // names start with a timestamp
        let path = match paths.as_slice() {
            [] => bail!("no session matches {query:?}"),
            [.., newest] if query.is_empty() => newest.clone(),
            [only] => only.clone(),
            many => bail!("{} sessions match {query:?}; be more specific", many.len()),
        };

        let mut id = None;
        let mut last_id = None;
        let mut messages = Vec::new();
        for line in BufReader::new(File::open(&path)?).lines() {
            // Skip unparseable lines, e.g. a partial final write after a crash.
            match serde_json::from_str(&line?) {
                Ok(Record::Session { id: sid, .. }) => id = Some(sid),
                Ok(Record::Message {
                    id: mid, message, ..
                }) => {
                    last_id = Some(mid);
                    messages.push(message);
                }
                Err(_) => {}
            }
        }
        let id = id.with_context(|| format!("{} has no session header", path.display()))?;
        Ok((
            Self {
                id,
                file: open(&path)?,
                path,
                last_id,
            },
            messages,
        ))
    }

    pub fn append(&mut self, message: &Message) -> Result<()> {
        let id = uuid::Uuid::new_v4().to_string();
        self.write(&Record::Message {
            id: id.clone(),
            parent_id: self.last_id.clone(),
            ts: Utc::now(),
            message: message.clone(),
        })?;
        self.last_id = Some(id);
        Ok(())
    }

    fn write(&mut self, record: &Record) -> Result<()> {
        let mut line = serde_json::to_string(record)?;
        line.push('\n');
        self.file.write_all(line.as_bytes())?;
        Ok(())
    }
}

/// Open for append, owner-only: sessions can contain file contents and command output.
fn open(path: &Path) -> Result<File> {
    Ok(OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)?)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::model::{Block, Role};

    #[test]
    fn round_trips_messages_and_chains_parents() {
        let dir = crate::tools::temp_dir("session");
        let mut s = Session::create(&dir, Path::new("/w"), "anthropic", "m").unwrap();
        let thinking = Message {
            role: Role::Assistant,
            content: vec![Block::Thinking {
                provider: "anthropic".into(),
                text: "t".into(),
                raw: json!({"type": "thinking", "thinking": "t", "signature": "s"}),
            }],
        };
        s.append(&Message::user_text("hi")).unwrap();
        s.append(&thinking).unwrap();
        let id = s.id.clone();

        let (mut resumed, messages) = Session::resume(&dir, &id[..8]).unwrap();
        assert_eq!(resumed.id, id);
        assert_eq!(messages, vec![Message::user_text("hi"), thinking]);
        resumed.append(&Message::user_text("again")).unwrap();

        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&s.path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["type"], "session");
        assert_eq!(lines[1]["parent_id"], serde_json::Value::Null);
        assert_eq!(lines[2]["parent_id"], lines[1]["id"]);
        assert_eq!(lines[3]["parent_id"], lines[2]["id"]);
    }

    #[test]
    fn empty_query_resumes_newest() {
        let dir = crate::tools::temp_dir("session-newest");
        std::fs::write(dir.join("20200101T000000-old.jsonl"), "{\"type\":\"session\",\"id\":\"old\",\"cwd\":\"/\",\"provider\":\"p\",\"model\":\"m\",\"created_at\":\"2020-01-01T00:00:00Z\"}\n").unwrap();
        let s = Session::create(&dir, Path::new("/w"), "p", "m").unwrap();
        assert_eq!(Session::resume(&dir, "").unwrap().0.id, s.id);
    }
}
