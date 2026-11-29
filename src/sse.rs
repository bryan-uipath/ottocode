//! Minimal Server-Sent Events parsing shared by provider adapters.

use anyhow::Result;
use futures_util::StreamExt;
use serde_json::Value;

/// Incremental parser: feed raw bytes, get the `data:` payload of each complete event.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
}

impl SseParser {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        // Normalize CRLF so events always end in "\n\n".
        self.buf.extend(chunk.iter().filter(|&&b| b != b'\r'));
        let mut events = Vec::new();
        while let Some(end) = self.buf.windows(2).position(|w| w == b"\n\n") {
            let raw: Vec<u8> = self.buf.drain(..end + 2).collect();
            let text = String::from_utf8_lossy(&raw);
            let data: Vec<&str> = text
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(|d| d.strip_prefix(' ').unwrap_or(d))
                .collect();
            if !data.is_empty() {
                events.push(data.join("\n"));
            }
        }
        events
    }
}

/// Stream a response body, calling `f` with each event's JSON payload.
pub async fn for_each_event(
    resp: reqwest::Response,
    mut f: impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    let mut body = resp.bytes_stream();
    let mut parser = SseParser::default();
    while let Some(chunk) = body.next().await {
        for data in parser.push(&chunk?) {
            if data != "[DONE]" {
                f(serde_json::from_str(&data)?)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_events_across_chunks() {
        let mut p = SseParser::default();
        assert!(p.push(b"event: a\ndata: {\"x\"").is_empty());
        assert_eq!(p.push(b":1}\n\ndata: 2\n\n"), vec!["{\"x\":1}", "2"]);
    }

    #[test]
    fn handles_crlf_multiline_and_comments() {
        let mut p = SseParser::default();
        assert_eq!(
            p.push(b": ping\r\n\r\ndata: a\r\ndata: b\r\n\r\n"),
            vec!["a\nb"]
        );
    }

    #[test]
    fn keeps_utf8_split_across_chunks() {
        let mut p = SseParser::default();
        let bytes = "data: é\n\n".as_bytes();
        assert!(p.push(&bytes[..7]).is_empty());
        assert_eq!(p.push(&bytes[7..]), vec!["é"]);
    }
}
