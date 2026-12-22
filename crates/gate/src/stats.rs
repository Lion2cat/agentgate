//! Bounded, zero-bloat hygiene & context-cleaning telemetry store (`~/.agentgate/stats.json`).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

const MAX_RECENT_EVENTS: usize = 120;
const MAX_ALERTS: usize = 50;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelStats {
    pub requests: u64,
    pub errors: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
    pub cleaned_tokens_saved: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RequestEvent {
    pub timestamp_unix: u64,
    pub inbound_format: String,
    pub requested_model: String,
    pub routed_provider: String,
    pub routed_model: String,
    pub status: u16,
    pub latency_ms: u64,
    pub raw_chars: usize,
    pub cleaned_chars: usize,
    pub est_tokens_saved: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct StatsSnapshot {
    pub total_requests: u64,
    pub total_errors: u64,
    pub total_failovers: u64,
    pub total_raw_chars: u64,
    pub total_cleaned_chars: u64,
    pub total_tokens_saved: u64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cache_read_tokens: u64,
    pub total_cache_creation_tokens: u64,
    pub disk_bytes_reclaimed: u64,
    pub disk_items_cleaned: u64,
    pub by_model: BTreeMap<String, ModelStats>,
    pub scan_alerts: VecDeque<String>,
    pub recent: VecDeque<RequestEvent>,
    pub watched_cursors: BTreeMap<String, u64>,
}

impl StatsSnapshot {
    /// Prompt cache hit rate across all tracked prompt tokens (`0.0..=100.0`).
    pub fn cache_hit_pct(&self) -> f64 {
        let denom =
            self.total_input_tokens + self.total_cache_read_tokens + self.total_cache_creation_tokens;
        if denom == 0 {
            0.0
        } else {
            (self.total_cache_read_tokens as f64 / denom as f64) * 100.0
        }
    }

    /// Context garbage reduction percentage across tool outputs (`0.0..=100.0`).
    pub fn context_reduction_pct(&self) -> f64 {
        if self.total_raw_chars == 0 {
            0.0
        } else {
            let saved = self.total_raw_chars.saturating_sub(self.total_cleaned_chars);
            (saved as f64 / self.total_raw_chars as f64) * 100.0
        }
    }

    /// Active context window size of the most recent turn (`input + cache_read`).
    pub fn latest_context_tokens(&self) -> u64 {
        self.recent
            .front()
            .map(|ev| ev.input_tokens + ev.cache_read_tokens)
            .unwrap_or(0)
    }
}

pub struct StatsStore {
    persist_path: PathBuf,
    inner: Mutex<StatsSnapshot>,
}

impl StatsStore {
    pub fn load_or_new(state_dir: &Path) -> Self {
        let persist_path = state_dir.join("stats.json");
        let snap = fs::read_to_string(&persist_path)
            .ok()
            .and_then(|s| serde_json::from_str::<StatsSnapshot>(&s).ok())
            .unwrap_or_default();
        Self {
            persist_path,
            inner: Mutex::new(snap),
        }
    }

    pub fn record_request(&self, ev: RequestEvent, failovers: u64, alerts: Vec<String>) {
        let mut g = self.inner.lock().unwrap();
        g.total_requests += 1;
        if ev.status >= 400 {
            g.total_errors += 1;
        }
        g.total_failovers += failovers;
        g.total_raw_chars += ev.raw_chars as u64;
        g.total_cleaned_chars += ev.cleaned_chars as u64;
        g.total_tokens_saved += ev.est_tokens_saved;
        g.total_input_tokens += ev.input_tokens;
        g.total_output_tokens += ev.output_tokens;
        g.total_cache_read_tokens += ev.cache_read_tokens;

        let key = format!("{}/{}", ev.routed_provider, ev.routed_model);
        let m = g.by_model.entry(key).or_default();
        m.requests += 1;
        if ev.status >= 400 {
            m.errors += 1;
        }
        m.input_tokens += ev.input_tokens;
        m.output_tokens += ev.output_tokens;
        m.cache_read_tokens += ev.cache_read_tokens;
        m.cleaned_tokens_saved += ev.est_tokens_saved;

        for a in alerts {
            if !g.scan_alerts.iter().any(|x| x == &a) {
                g.scan_alerts.push_front(a);
                while g.scan_alerts.len() > MAX_ALERTS {
                    g.scan_alerts.pop_back();
                }
            }
        }

        g.recent.push_front(ev);
        while g.recent.len() > MAX_RECENT_EVENTS {
            g.recent.pop_back();
        }
        let cloned = g.clone();
        drop(g);
        let _ = self.persist(&cloned);
    }

    pub fn record_disk_reclaimed(&self, items: usize, bytes: u64) {
        if items == 0 && bytes == 0 {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        g.disk_items_cleaned += items as u64;
        g.disk_bytes_reclaimed += bytes;
        let cloned = g.clone();
        drop(g);
        let _ = self.persist(&cloned);
    }

    pub fn reset(&self) {
        let mut g = self.inner.lock().unwrap();
        *g = StatsSnapshot::default();
        let cloned = g.clone();
        drop(g);
        let _ = self.persist(&cloned);
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        self.inner.lock().unwrap().clone()
    }

    pub fn cursor_for(&self, key: &str) -> u64 {
        self.inner
            .lock()
            .unwrap()
            .watched_cursors
            .get(key)
            .copied()
            .unwrap_or(0)
    }

    pub fn set_cursor(&self, key: String, offset: u64) {
        let mut g = self.inner.lock().unwrap();
        if g.watched_cursors.get(&key) == Some(&offset) {
            return;
        }
        g.watched_cursors.insert(key, offset);
        let cloned = g.clone();
        drop(g);
        let _ = self.persist(&cloned);
    }

    fn persist(&self, snap: &StatsSnapshot) -> std::io::Result<()> {
        if let Some(parent) = self.persist_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = self.persist_path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(snap).unwrap_or_default();
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &self.persist_path)?;
        Ok(())
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
