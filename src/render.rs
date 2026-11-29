//! Terminal output.

use std::io::{IsTerminal, Write, stdout};
use std::sync::OnceLock;

use crate::model::{Delta, Usage};

const DIM: &str = "2";
const ITALIC: &str = "3";
const BOLD: &str = "1";
const RED: &str = "31";
const CYAN: &str = "36";

/// Wrap `s` in an ANSI style, unless stdout isn't a terminal or NO_COLOR is set.
fn style(s: &str, codes: &[&str]) -> String {
    static COLOR: OnceLock<bool> = OnceLock::new();
    let color =
        *COLOR.get_or_init(|| stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none());
    if color {
        format!("\x1b[{}m{s}\x1b[0m", codes.join(";"))
    } else {
        s.to_string()
    }
}

#[derive(PartialEq)]
enum Kind {
    Thinking,
    Text,
}

/// Renders one streamed response: thinking dimmed, text plain.
#[derive(Default)]
pub struct StreamRenderer {
    current: Option<Kind>,
}

impl StreamRenderer {
    pub fn delta(&mut self, d: Delta) {
        let (kind, text) = match d {
            Delta::Thinking(t) => (Kind::Thinking, t),
            Delta::Text(t) => (Kind::Text, t),
        };
        if self.current.as_ref().is_some_and(|k| *k != kind) {
            println!("\n");
        }
        let text = sanitize(&text);
        match kind {
            Kind::Thinking => print!("{}", style(&text, &[DIM, ITALIC])),
            Kind::Text => print!("{text}"),
        }
        let _ = stdout().flush();
        self.current = Some(kind);
    }

    pub fn finish(&mut self) {
        if self.current.is_some() {
            println!();
        }
    }
}

/// e.g. "↳ 1.2k in · 350 out · 12.0k cache read · $0.0123 (session $0.41)"
pub fn usage(u: &Usage, cost: Option<f64>, session_cost: f64) {
    let mut parts = vec![
        format!("{} in", count(u.input_tokens)),
        format!("{} out", count(u.output_tokens)),
    ];
    if u.cache_read_tokens > 0 {
        parts.push(format!("{} cache read", count(u.cache_read_tokens)));
    }
    if u.cache_write_tokens > 0 {
        parts.push(format!("{} cache write", count(u.cache_write_tokens)));
    }
    if let Some(c) = cost {
        parts.push(format!("${c:.4} (session ${session_cost:.2})"));
    }
    println!("{}", style(&format!("↳ {}", parts.join(" · ")), &[DIM]));
}

fn count(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

/// Multi-line calls show a line count and a gutter on every line, so nothing
/// can hide below what looks like the end of the command.
pub fn tool_call(summary: &str) {
    let summary = sanitize(summary);
    let lines: Vec<&str> = summary.lines().collect();
    if lines.len() <= 1 {
        println!("{} {}", style("⏺", &[CYAN]), style(&summary, &[BOLD]));
        return;
    }
    println!(
        "{} {}",
        style("⏺", &[CYAN]),
        style(&format!("({} lines)", lines.len()), &[DIM])
    );
    for line in lines {
        println!("  {} {}", style("│", &[CYAN]), style(line, &[BOLD]));
    }
}

pub fn preview(text: &str) {
    for line in sanitize(text.trim_end()).lines() {
        println!("  {}", style(line, &[DIM]));
    }
}

const RESULT_LINES: usize = 4;

/// First few lines of a tool result, e.g. "  ⎿ line1 … +12 lines".
pub fn tool_result(content: &str, is_error: bool) {
    let content = sanitize(content);
    let total = content.lines().count();
    for (i, line) in content.lines().take(RESULT_LINES).enumerate() {
        let prefix = if i == 0 { "  ⎿ " } else { "    " };
        let styled = if is_error {
            style(line, &[RED])
        } else {
            style(line, &[DIM])
        };
        println!("{prefix}{styled}");
    }
    if total > RESULT_LINES {
        println!(
            "    {}",
            style(&format!("… +{} lines", total - RESULT_LINES), &[DIM])
        );
    }
}

pub enum Approval {
    Yes,
    Always,
    No,
}

/// Ask before running a side-effecting tool. EOF or anything unrecognized means no.
pub fn confirm() -> Approval {
    let prompt = format!(
        "  {} [y]es / [a]lways for this tool / [N]o: ",
        style("Allow?", &[BOLD])
    );
    match ask(&prompt).to_lowercase().as_str() {
        "y" | "yes" => Approval::Yes,
        "a" | "always" => Approval::Always,
        _ => Approval::No,
    }
}

pub enum RefusalChoice {
    Retry,
    Switch(String),
    Discard,
}

/// Report a refusal and ask what to do. EOF or anything unrecognized discards.
pub fn refusal(detail: Option<&str>) -> RefusalChoice {
    let detail = detail
        .map(|d| format!(" ({})", sanitize(d)))
        .unwrap_or_default();
    println!("{}", style(&format!("Response refused{detail}."), &[RED]));
    match ask("  [r]etry / [s]witch model / [D]iscard: ")
        .to_lowercase()
        .as_str()
    {
        "r" | "retry" => RefusalChoice::Retry,
        "s" | "switch" => match ask("  model: ") {
            m if m.is_empty() => RefusalChoice::Discard,
            m => RefusalChoice::Switch(m),
        },
        _ => RefusalChoice::Discard,
    }
}

/// Print `prompt` and read one trimmed line; empty on EOF or error.
fn ask(prompt: &str) -> String {
    print!("{prompt}");
    let _ = stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    line.trim().to_string()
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
    println!("{}", style(msg, &[DIM]));
}

pub fn error(err: &anyhow::Error) {
    eprintln!("{}", style(&format!("error: {err:#}"), &[RED]));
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

    #[test]
    fn formats_counts() {
        assert_eq!(count(999), "999");
        assert_eq!(count(12_345), "12.3k");
    }
}
