//! Zero-scan live session log tailer for official OAuth-authenticated agents
//! (Antigravity CLI / Desktop App, Claude Code OAuth, Gemini CLI) whose network
//! traffic goes directly to vendor backends rather than through `BASE_URL`.
//!
//! Strictly zero full-disk scan: inspects only the single most recently modified
//! session folder in known agent directories and seeks directly to the last byte offset.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use gate_clean::text;
use serde_json::Value;

use crate::pricing::lookup_price;
use crate::stats::{RequestEvent, StatsStore, now_unix};

pub fn spawn_live_session_watcher(home_dir: PathBuf, stats: Arc<StatsStore>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(1200));
        loop {
            interval.tick().await;
            let _ = poll_once(&home_dir, &stats);
        }
    });
}

/// Run a single fast metadata-bounded poll pass (exposed for CLI `gate stats` sync too).
pub fn poll_once(home_dir: &Path, stats: &StatsStore) -> usize {
    let mut events_ingested = 0;
    if let Some(agy_file) = newest_antigravity_transcript(home_dir) {
        events_ingested += tail_antigravity_jsonl(&agy_file, stats);
    }
    if let Some(claude_file) = newest_claude_transcript(home_dir) {
        events_ingested += tail_claude_jsonl(&claude_file, stats);
    }
    events_ingested
}

fn newest_antigravity_transcript(home_dir: &Path) -> Option<PathBuf> {
    let brain = home_dir
        .join(".gemini")
        .join("antigravity-cli")
        .join("brain");
    let rd = fs::read_dir(&brain).ok()?;
    let mut dirs: Vec<(SystemTime, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            if m.is_dir() {
                Some((m.modified().ok()?, e.path()))
            } else {
                None
            }
        })
        .collect();
    // Only check the top 3 most recently modified conversation dirs!
    dirs.sort_by(|a, b| b.0.cmp(&a.0));

    let mut best: Option<(SystemTime, PathBuf)> = None;
    for (_, d) in dirs.into_iter().take(3) {
        let log = d
            .join(".system_generated")
            .join("logs")
            .join("transcript.jsonl");
        if let Ok(meta) = fs::metadata(&log)
            && let Ok(mtime) = meta.modified()
        {
            match &best {
                Some((bm, _)) if *bm >= mtime => {}
                _ => best = Some((mtime, log)),
            }
        }
    }
    best.map(|(_, p)| p)
}

fn newest_claude_transcript(home_dir: &Path) -> Option<PathBuf> {
    let projects = home_dir.join(".claude").join("projects");
    let rd = fs::read_dir(&projects).ok()?;
    let mut proj_dirs: Vec<(SystemTime, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            if m.is_dir() {
                Some((m.modified().ok()?, e.path()))
            } else {
                None
            }
        })
        .collect();
    proj_dirs.sort_by(|a, b| b.0.cmp(&a.0));

    let mut best: Option<(SystemTime, PathBuf)> = None;
    for (_, dir) in proj_dirs.into_iter().take(2) {
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        for f in files.flatten() {
            let p = f.path();
            if p.extension().and_then(|x| x.to_str()) != Some("jsonl") {
                continue;
            }
            if let Ok(meta) = f.metadata()
                && let Ok(mtime) = meta.modified()
            {
                match &best {
                    Some((bm, _)) if *bm >= mtime => {}
                    _ => best = Some((mtime, p)),
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

fn tail_antigravity_jsonl(path: &Path, stats: &StatsStore) -> usize {
    let key = path.to_string_lossy().to_string();
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    let file_len = meta.len();
    let prev_offset = stats.cursor_for(&key);
    let start_offset = if prev_offset > file_len { 0 } else { prev_offset };
    if start_offset == file_len {
        return 0;
    }

    let Ok(mut file) = File::open(path) else {
        return 0;
    };
    if file.seek(SeekFrom::Start(start_offset)).is_err() {
        return 0;
    }

    let mut reader = BufReader::new(file);
    let mut pos = start_offset;
    let mut line = String::new();
    let mut count = 0usize;

    // Accumulate compressible tool-output bloat between planner turns.
    let mut pending_raw_chars = 0usize;
    let mut pending_clean_chars = 0usize;

    loop {
        line.clear();
        let Ok(n) = reader.read_line(&mut line) else {
            break;
        };
        if n == 0 {
            break;
        }
        // Only advance past complete newline-terminated JSONL records!
        if !line.ends_with('\n') {
            break;
        }
        pos += n as u64;

        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };

        let step_type = val.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if step_type == "GENERIC" {
            if let Some(c) = val.get("content").and_then(|x| x.as_str()) {
                pending_raw_chars += c.len();
                let l0 = text::lossless(c);
                let after = text::squeeze(&l0, 6_000, 40, 40, 30, 20).unwrap_or(l0);
                pending_clean_chars += after.len();
            }
            continue;
        }

        if step_type == "PLANNER_RESPONSE" {
            let model = val
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("gemini")
                .to_string();
            let input_tokens = val.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
            let output_tokens = val
                .get("output_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(0);
            let cache_read_tokens = val
                .get("cache_read_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(0);

            if input_tokens == 0 && output_tokens == 0 && cache_read_tokens == 0 {
                continue;
            }

            let alerts = inspect_agy_tool_calls(val.get("tool_calls"));
            let saved_chars = pending_raw_chars.saturating_sub(pending_clean_chars);
            let est_tokens_saved = (saved_chars / 4) as u64;

            let price = lookup_price(&model);
            let cost_usd = price.cost_usd(input_tokens, output_tokens, cache_read_tokens, 0);
            let saved_usd = price.saved_usd(est_tokens_saved);

            let ev = RequestEvent {
                timestamp_unix: now_unix(),
                inbound_format: "agy-log".to_string(),
                requested_model: model.clone(),
                routed_provider: "antigravity".to_string(),
                routed_model: model,
                status: 200,
                latency_ms: 0,
                raw_chars: pending_raw_chars,
                cleaned_chars: pending_clean_chars,
                est_tokens_saved,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cost_usd,
                saved_usd,
            };
            stats.record_request(ev, 0, alerts);
            pending_raw_chars = 0;
            pending_clean_chars = 0;
            count += 1;
        }
    }

    stats.set_cursor(key, pos);
    count
}

fn tail_claude_jsonl(path: &Path, stats: &StatsStore) -> usize {
    let key = path.to_string_lossy().to_string();
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    let file_len = meta.len();
    let prev_offset = stats.cursor_for(&key);
    let start_offset = if prev_offset > file_len { 0 } else { prev_offset };
    if start_offset == file_len {
        return 0;
    }
    let Ok(mut file) = File::open(path) else {
        return 0;
    };
    if file.seek(SeekFrom::Start(start_offset)).is_err() {
        return 0;
    }

    let mut reader = BufReader::new(file);
    let mut pos = start_offset;
    let mut line = String::new();
    let mut count = 0usize;

    loop {
        line.clear();
        let Ok(n) = reader.read_line(&mut line) else {
            break;
        };
        if n == 0 || !line.ends_with('\n') {
            break;
        }
        pos += n as u64;
        if !line.contains("\"usage\"") {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let Some(msg) = val.get("message") else {
            continue;
        };
        let Some(u) = msg.get("usage") else {
            continue;
        };
        let model = msg
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or("claude")
            .to_string();
        let input_tokens = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
        let output_tokens = u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
        let cache_read_tokens = u
            .get("cache_read_input_tokens")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        if input_tokens == 0 && output_tokens == 0 && cache_read_tokens == 0 {
            continue;
        }
        let price = lookup_price(&model);
        let cost_usd = price.cost_usd(input_tokens, output_tokens, cache_read_tokens, 0);
        let ev = RequestEvent {
            timestamp_unix: now_unix(),
            inbound_format: "cc-log".to_string(),
            requested_model: model.clone(),
            routed_provider: "claude-oauth".to_string(),
            routed_model: model,
            status: 200,
            latency_ms: 0,
            raw_chars: 0,
            cleaned_chars: 0,
            est_tokens_saved: 0,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cost_usd,
            saved_usd: 0.0,
        };
        stats.record_request(ev, 0, Vec::new());
        count += 1;
    }

    stats.set_cursor(key, pos);
    count
}

fn inspect_agy_tool_calls(tc_val: Option<&Value>) -> Vec<String> {
    let Some(arr) = tc_val.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut alerts = Vec::new();
    for tc in arr {
        let name = tc.get("name").and_then(|n| n.as_str()).unwrap_or("");
        if name == "run_command"
            && let Some(cmd) = tc
                .get("args")
                .and_then(|a| a.get("CommandLine"))
                .and_then(|c| c.as_str())
        {
            let low = cmd.to_ascii_lowercase();
            if low.contains("find / ")
                || low.contains("dir /s c:\\")
                || (low.contains("get-childitem")
                    && low.contains("-recurse")
                    && (low.ends_with("c:\\") || low.contains(" c:\\ ")))
            {
                alerts.push(format!("Antigravity command ran wide root scan: {cmd}"));
            }
        }
    }
    alerts
}
