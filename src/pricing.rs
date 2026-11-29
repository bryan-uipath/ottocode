//! Estimated cost per response. APIs report tokens, not dollars.

use crate::model::Usage;

/// USD per million tokens: (input, output, cache read). Cache writes bill at 1.25x input (5-minute TTL).
fn rates(model: &str) -> Option<(f64, f64, f64)> {
    match model {
        "claude-fable-5-2" => Some((8.0, 40.0, 0.20)),
        "claude-opus-5-5" => Some((4.0, 20.0, 0.20)),
        "claude-sonnet-5-5" => Some((2.0, 10.0, 0.10)),
        _ => None,
    }
}

pub fn cost(model: &str, u: &Usage) -> Option<f64> {
    let (input, output, cache_read) = rates(model)?;
    let tokens = |n: u64, rate: f64| n as f64 * rate / 1e6;
    Some(
        tokens(u.input_tokens, input)
            + tokens(u.output_tokens, output)
            + tokens(u.cache_read_tokens, cache_read)
            + tokens(u.cache_write_tokens, input * 1.25),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prices_known_models_only() {
        let u = Usage {
            input_tokens: 1_000_000,
            output_tokens: 1_000_000,
            cache_read_tokens: 1_000_000,
            cache_write_tokens: 1_000_000,
        };
        assert_eq!(cost("claude-opus-5-5", &u), Some(4.0 + 20.0 + 0.2 + 5.0));
        assert_eq!(cost("unknown", &u), None);
    }
}
