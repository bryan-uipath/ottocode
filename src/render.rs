//! Terminal output.

use std::io::{Write, stdout};

use crate::model::{Delta, Usage};

/// Renders one streamed response.
#[derive(Default)]
pub struct StreamRenderer {
    wrote: bool,
}

impl StreamRenderer {
    pub fn delta(&mut self, d: Delta) {
        if let Delta::Text(t) = d {
            print!("{t}");
            let _ = stdout().flush();
            self.wrote = true;
        }
    }

    pub fn finish(&mut self) {
        if self.wrote {
            println!();
        }
    }
}

pub fn usage(u: &Usage) {
    println!(
        "[in {} · out {} · cache read {} · cache write {}]",
        u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens
    );
}

pub fn notice(msg: &str) {
    println!("{msg}");
}

pub fn error(err: &anyhow::Error) {
    eprintln!("error: {err:#}");
}
