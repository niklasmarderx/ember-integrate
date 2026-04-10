//! Session usage tracker.

use ember_llm::TokenUsage;

#[derive(Default)]
pub struct CostBreakdown {
    pub input_cost_usd: f64,
    pub output_cost_usd: f64,
    pub cache_read_cost_usd: f64,
    pub cache_creation_cost_usd: f64,
}

impl CostBreakdown {
    pub fn total_cost_usd(&self) -> f64 {
        self.input_cost_usd + self.output_cost_usd
            + self.cache_read_cost_usd
            + self.cache_creation_cost_usd
    }
}

pub struct SessionUsageTracker {
    model: String,
    total_input: u64,
    total_output: u64,
}

impl SessionUsageTracker {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            total_input: 0,
            total_output: 0,
        }
    }

    pub fn record_turn(&mut self, usage: TokenUsage) {
        self.total_input += usage.input_tokens as u64;
        self.total_output += usage.output_tokens as u64;
    }

    pub fn total_tokens(&self) -> (u64, u64) {
        (self.total_input, self.total_output)
    }

    pub fn total_cost(&self) -> CostBreakdown {
        CostBreakdown::default()
    }

    pub fn format_summary(&self) -> String {
        format!(
            "Model: {} | In: {} | Out: {}",
            self.model, self.total_input, self.total_output
        )
    }
}
