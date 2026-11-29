pub mod anthropic;
pub mod openai;

use std::time::Duration;

use anyhow::{Result, bail};
use async_trait::async_trait;

use crate::model::{Delta, Request, Turn};

/// A model API. Implementations own all wire-format knowledge.
#[async_trait]
pub trait Provider: Send + Sync {
    fn model(&self) -> &str;
    fn set_model(&mut self, model: String);

    /// Stream one response, reporting live output through `on_delta`.
    async fn stream(
        &self,
        req: &Request<'_>,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Turn>;
}

const MAX_RETRIES: u32 = 3;

/// Send a request, retrying rate limits, overloads and connection failures with backoff.
pub(crate) async fn send(builder: reqwest::RequestBuilder) -> Result<reqwest::Response> {
    let mut delay = Duration::from_secs(1);
    for attempt in 0..=MAX_RETRIES {
        let Some(req) = builder.try_clone() else {
            bail!("request body is not cloneable");
        };
        let last = attempt == MAX_RETRIES;
        match req.send().await {
            Ok(resp) if resp.status().is_success() => return Ok(resp),
            // 429 rate limit, 5xx server errors, 529 overloaded.
            Ok(resp) if !last && (resp.status() == 429 || resp.status().is_server_error()) => {}
            Ok(resp) => {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                bail!("HTTP {status}: {body}");
            }
            Err(e) if !last && (e.is_connect() || e.is_timeout()) => {}
            Err(e) => return Err(e.into()),
        }
        tokio::time::sleep(delay).await;
        delay *= 2;
    }
    bail!("retries exhausted")
}

pub(crate) fn http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        // Per-read timeout; long streams are fine as long as bytes keep arriving.
        .read_timeout(Duration::from_secs(300))
        .build()?)
}
