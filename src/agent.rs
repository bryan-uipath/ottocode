//! The agent loop: send history, stream the reply, record it.

use anyhow::Result;

use crate::model::{Message, Request, StopReason};
use crate::provider::Provider;
use crate::render::{self, StreamRenderer};

pub struct Agent {
    provider: Box<dyn Provider>,
    system: String,
    messages: Vec<Message>,
}

impl Agent {
    pub fn new(provider: Box<dyn Provider>, system: String) -> Self {
        Self {
            provider,
            system,
            messages: Vec::new(),
        }
    }

    /// Run one user prompt to completion.
    pub async fn turn(&mut self, prompt: String) -> Result<()> {
        self.messages.push(Message::user_text(prompt));
        let req = Request {
            system: &self.system,
            messages: &self.messages,
            tools: &[],
        };
        let mut renderer = StreamRenderer::default();
        let turn = self
            .provider
            .stream(&req, &mut |d| renderer.delta(d))
            .await?;
        renderer.finish();
        render::usage(&turn.usage);
        // A refused response's partial output is discarded, not kept as history.
        if turn.stop == StopReason::Refusal {
            render::notice("[response refused]");
            return Ok(());
        }
        self.messages.push(turn.message);
        Ok(())
    }
}
