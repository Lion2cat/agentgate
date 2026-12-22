//! Built-in model pricing table (USD per 1M tokens), derived from LiteLLM's
//! public catalog so cost & cleaning-savings estimates work offline with zero network fetch.

#[derive(Clone, Copy, Debug)]
pub struct ModelPrice {
    pub input_per_m: f64,
    pub output_per_m: f64,
    pub cache_read_per_m: f64,
    pub cache_write_per_m: f64,
}

impl ModelPrice {
    pub const fn new(inp: f64, out: f64, cache_read: f64, cache_write: f64) -> Self {
        Self {
            input_per_m: inp,
            output_per_m: out,
            cache_read_per_m: cache_read,
            cache_write_per_m: cache_write,
        }
    }

    pub fn cost_usd(
        &self,
        uncached_input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
    ) -> f64 {
        (uncached_input_tokens as f64 * self.input_per_m
            + output_tokens as f64 * self.output_per_m
            + cache_read_tokens as f64 * self.cache_read_per_m
            + cache_write_tokens as f64 * self.cache_write_per_m)
            / 1_000_000.0
    }

    pub fn saved_usd(&self, saved_input_tokens: u64) -> f64 {
        (saved_input_tokens as f64 * self.input_per_m) / 1_000_000.0
    }
}

pub fn lookup_price(model: &str) -> ModelPrice {
    let m = model.to_ascii_lowercase();

    // Local / self-hosted models
    if m.contains("ollama") || m.starts_with("local/") || m.contains("llama3") || m.contains("qwen2.5-coder:") {
        return ModelPrice::new(0.0, 0.0, 0.0, 0.0);
    }

    // Anthropic Claude family
    if m.contains("opus") {
        return ModelPrice::new(15.0, 75.0, 1.50, 18.75);
    }
    if m.contains("haiku") {
        return ModelPrice::new(0.80, 4.0, 0.08, 1.00);
    }
    if m.contains("sonnet") || m.contains("claude") {
        return ModelPrice::new(3.0, 15.0, 0.30, 3.75);
    }

    // DeepSeek family
    if m.contains("deepseek-reasoner") || m.contains("deepseek-r1") {
        return ModelPrice::new(0.55, 2.19, 0.14, 0.55);
    }
    if m.contains("deepseek") {
        return ModelPrice::new(0.27, 1.10, 0.07, 0.27);
    }

    // Google Gemini family
    if m.contains("gemini") && m.contains("flash") {
        return ModelPrice::new(0.15, 0.60, 0.0375, 0.15);
    }
    if m.contains("gemini") {
        return ModelPrice::new(1.25, 10.0, 0.31, 1.25);
    }

    // OpenAI family
    if m.contains("mini") || m.contains("nano") {
        return ModelPrice::new(0.40, 1.60, 0.10, 0.40);
    }
    if m.starts_with("o1") || m.starts_with("o3") || m.contains("/o3") {
        return ModelPrice::new(2.0, 8.0, 0.50, 2.0);
    }
    if m.contains("gpt-4") || m.contains("gpt-5") || m.contains("codex") {
        return ModelPrice::new(2.50, 10.0, 0.625, 2.50);
    }

    // Fallback mid-tier default
    ModelPrice::new(2.0, 8.0, 0.50, 2.0)
}
