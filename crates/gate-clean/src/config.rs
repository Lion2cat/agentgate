use serde::{Deserialize, Serialize};

/// Cleaning aggressiveness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    /// Pass requests through untouched.
    Off,
    /// L0: lossless (ANSI codes, progress-bar frames, repeated lines, whitespace).
    Safe,
    /// L0 + L1: squeeze huge shell/log outputs, de-duplicate identical results.
    Normal,
    /// L0 + L1 + L2: elide stale file reads and old bulky outputs.
    #[default]
    Aggressive,
}

impl std::str::FromStr for Level {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Ok(Level::Off),
            "safe" | "l0" | "lossless" => Ok(Level::Safe),
            "normal" | "l1" => Ok(Level::Normal),
            "aggressive" | "l2" | "max" => Ok(Level::Aggressive),
            other => Err(format!("unknown clean level '{other}' (off|safe|normal|aggressive)")),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CleanConfig {
    pub level: Level,
    /// The most recent N tool results are never touched by L2 and only
    /// non-file-read outputs among them are squeezed by L1.
    pub protect_recent: usize,
    /// Boundaries move in steps of this many tool results (cache friendliness).
    pub epoch: usize,
    /// L1: outputs longer than this (chars) get squeezed.
    pub long_output_chars: usize,
    pub head_lines: usize,
    pub tail_lines: usize,
    /// Max verbatim "important" (error/warn) lines kept from a squeezed middle.
    pub max_important_lines: usize,
    /// Max templates listed for a squeezed middle.
    pub max_templates: usize,
    /// L2: old outputs longer than this get reduced to head/tail.
    pub old_output_chars: usize,
    pub old_head_lines: usize,
    pub old_tail_lines: usize,
    /// Identical results shorter than this are not de-duplicated.
    pub dedupe_min_chars: usize,
}

impl Default for CleanConfig {
    fn default() -> Self {
        Self {
            level: Level::Aggressive,
            protect_recent: 6,
            epoch: 4,
            long_output_chars: 6_000,
            head_lines: 40,
            tail_lines: 40,
            max_important_lines: 30,
            max_templates: 20,
            old_output_chars: 1_500,
            old_head_lines: 8,
            old_tail_lines: 8,
            dedupe_min_chars: 300,
        }
    }
}
