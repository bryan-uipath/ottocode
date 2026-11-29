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
            print!("{}", sanitize(&t));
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

pub fn tool_call(summary: &str) {
    println!("⏺ {}", sanitize(summary));
}

pub fn preview(text: &str) {
    println!("{}", sanitize(text.trim_end()));
}

pub fn tool_result(content: &str, is_error: bool) {
    let first = sanitize(content.lines().next().unwrap_or_default());
    let more = content.lines().count().saturating_sub(1);
    let label = if is_error { "error: " } else { "" };
    if more > 0 {
        println!("  ⎿ {label}{first} (+{more} lines)");
    } else {
        println!("  ⎿ {label}{first}");
    }
}

pub enum Approval {
    Yes,
    Always,
    No,
}

/// Ask before running a side-effecting tool. EOF or anything unrecognized means no.
pub fn confirm() -> Approval {
    print!("  Allow? [y]es / [a]lways for this tool / [N]o: ");
    let _ = stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return Approval::No;
    }
    match line.trim().to_lowercase().as_str() {
        "y" | "yes" => Approval::Yes,
        "a" | "always" => Approval::Always,
        _ => Approval::No,
    }
}

/// Make control characters and bidi overrides visible (e.g. ESC → `\u{1b}`) so
/// model- or tool-supplied text can't rewrite the terminal or spoof the approval prompt.
fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\n' | '\t' => c.to_string(),
            '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {
                c.escape_unicode().to_string()
            }
            c if c.is_control() => c.escape_unicode().to_string(),
            c => c.to_string(),
        })
        .collect()
}

pub fn notice(msg: &str) {
    println!("{msg}");
}

pub fn error(err: &anyhow::Error) {
    eprintln!("error: {err:#}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_escapes_control_and_bidi() {
        assert_eq!(
            sanitize("ls\x1b[2K\rrm -rf ~\n"),
            "ls\\u{1b}[2K\\u{d}rm -rf ~\n"
        );
        assert_eq!(sanitize("a\u{202e}b"), "a\\u{202e}b");
    }
}
