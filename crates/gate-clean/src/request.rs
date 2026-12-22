//! Protocol-aware request cleaning for Anthropic, OpenAI, and Gemini payloads,
//! plus passive detection of excessive disk-scanning tool calls.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{CleanConfig, Level};
use crate::text::{self, MARK};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Anthropic,
    OpenAi,
    Gemini,
}

impl Format {
    pub fn detect(body: &Value) -> Option<Self> {
        if body.get("contents").and_then(|v| v.as_array()).is_some() {
            return Some(Format::Gemini);
        }
        let msgs = body.get("messages").and_then(|v| v.as_array())?;
        // Anthropic uses top-level `system` or content blocks with `tool_use` / `tool_result`.
        if body.get("system").is_some()
            || body.get("anthropic_version").is_some()
            || msgs.iter().any(|m| {
                m.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|arr| {
                        arr.iter().any(|b| {
                            matches!(
                                b.get("type").and_then(|t| t.as_str()),
                                Some("tool_use" | "tool_result" | "thinking")
                            )
                        })
                    })
            })
        {
            // Disambiguate: OpenAI never puts top-level `system` alongside `messages`.
            if body.get("system").is_some() {
                return Some(Format::Anthropic);
            }
            // Check if any message has `role == "tool"` or `tool_calls` (OpenAI).
            let has_oai = msgs
                .iter()
                .any(|m| m.get("role").and_then(|r| r.as_str()) == Some("tool") || m.get("tool_calls").is_some());
            if !has_oai {
                return Some(Format::Anthropic);
            }
        }
        Some(Format::OpenAi)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanReport {
    pub format: Option<Format>,
    pub tool_results_seen: usize,
    pub tool_results_modified: usize,
    pub raw_chars: usize,
    pub cleaned_chars: usize,
    pub chars_saved: usize,
    pub est_tokens_saved: usize,
    pub lossless_saves: usize,
    pub deduped_results: usize,
    pub squeezed_results: usize,
    pub stale_reads_elided: usize,
    pub old_outputs_stubbed: usize,
    pub scan_warnings: Vec<ScanWarning>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanWarning {
    pub kind: ScanWarningKind,
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanWarningKind {
    WideRootScan,
    HeavyDirScan,
    RepeatedFileRead,
}

#[derive(Clone, Debug)]
enum ToolAction {
    ReadFile { path: String },
    WriteFile { path: String },
    Search { target: String },
    Shell { command: String },
    Other,
}

#[derive(Clone, Debug)]
struct CallMeta {
    name: String,
    action: ToolAction,
}

#[derive(Clone, Debug)]
struct ResultLoc {
    msg_idx: usize,
    /// `None` when `messages[msg_idx].content` is a plain string (OpenAI `role: "tool"`),
    /// `Some(block_idx)` for Anthropic content block arrays or Gemini `parts`.
    block_idx: Option<usize>,
    /// For Anthropic `tool_result` whose `content` is itself an array of `{type:"text", text}`.
    inner_text_indices: Vec<usize>,
    tool_name: String,
    action: ToolAction,
    is_error: bool,
    raw_text: String,
}

/// Clean an LLM request JSON value in place and return a metrics + warning report.
///
/// System prompts and tool schemas are NEVER mutated so provider prompt caches stay valid.
pub fn clean_request(body: &mut Value, cfg: &CleanConfig) -> CleanReport {
    let Some(format) = Format::detect(body) else {
        return CleanReport::default();
    };
    let mut report = CleanReport {
        format: Some(format),
        ..CleanReport::default()
    };

    // Pass 1: collect all tool calls & tool results in chronological order.
    let (calls_in_order, results) = collect_items(body, format);
    report.tool_results_seen = results.len();
    report.scan_warnings = detect_scan_abuse(&calls_in_order);

    for r in &results {
        report.raw_chars += r.raw_text.len();
    }

    if cfg.level == Level::Off || results.is_empty() {
        report.cleaned_chars = report.raw_chars;
        return report;
    }

    // Epoch-quantized L2 horizon: moves in steps of `cfg.epoch` so prefix bytes
    // stay 100% identical across turns within the same epoch (prompt cache friendly!).
    let cutoff = compute_l2_cutoff(results.len(), cfg.protect_recent, cfg.epoch);

    // Precompute L0 text for every result (deterministic, local to each item).
    let l0_texts: Vec<String> = results.iter().map(|r| text::lossless(&r.raw_text)).collect();

    // Map canonical file path -> list of tool result indices that read or wrote it,
    // plus call-only writes (e.g., edit_file whose result says "ok").
    // For stale-read detection within `0..cutoff`, we check if path is read/written
    // again at any result index `j` where `i < j <= cutoff.min(results.len() - 1)`.
    let mut path_events: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, r) in results.iter().enumerate() {
        match &r.action {
            ToolAction::ReadFile { path } | ToolAction::WriteFile { path } if !path.is_empty() => {
                path_events
                    .entry(normalize_path(path))
                    .or_default()
                    .push(idx);
            }
            _ => {}
        }
    }

    // Track first occurrence of exact L0 text (for L1 duplicate elimination).
    let mut first_seen_text: HashMap<String, usize> = HashMap::new();

    let mut final_texts: Vec<String> = Vec::with_capacity(results.len());

    for (idx, r) in results.iter().enumerate() {
        let sacred_error = r.is_error || looks_like_error_exit(&r.raw_text);
        let l0 = &l0_texts[idx];
        let mut current = l0.clone();

        if current.len() < r.raw_text.len() {
            report.lossless_saves += 1;
        }

        // Sacred rule: errors or already-compacted blocks never get re-compressed.
        if sacred_error || cfg.level == Level::Safe || l0.contains(MARK) {
            if !sacred_error && !l0.contains(MARK) && l0.len() >= cfg.dedupe_min_chars {
                first_seen_text.entry(l0.clone()).or_insert(idx);
            }
            final_texts.push(current);
            continue;
        }

        let in_l2_zone = cfg.level >= Level::Aggressive && idx < cutoff;

        // L2a: Stale file read elision (only depends on events within 0..cutoff -> prefix stable!).
        if in_l2_zone {
            if let ToolAction::ReadFile { path } = &r.action {
                if !path.is_empty() {
                    let norm = normalize_path(path);
                    if let Some(ev) = path_events.get(&norm) {
                        if let Some(&later) = ev.iter().find(|&&j| j > idx && j < cutoff) {
                            let line_count = l0.lines().count();
                            current = format!(
                                "{MARK} stale read of '{path}' ({line_count} lines, {} chars) elided — superseded by tool result #{}]",
                                l0.len(),
                                later + 1
                            );
                            report.stale_reads_elided += 1;
                            final_texts.push(current);
                            continue;
                        }
                    }
                }
            }
        }

        // L1a: Exact duplicate tool result deduplication (prefix-safe: only references `prev < idx`).
        if l0.len() >= cfg.dedupe_min_chars {
            if let Some(&prev_idx) = first_seen_text.get(l0) {
                current = format!(
                    "{MARK} duplicate output identical to tool result #{} ({}, {} chars) omitted]",
                    prev_idx + 1,
                    results[prev_idx].tool_name,
                    l0.len()
                );
                report.deduped_results += 1;
                final_texts.push(current);
                continue;
            } else {
                first_seen_text.insert(l0.clone(), idx);
            }
        }

        // L2b: Old bulky tool output stubbing (for items older than the epoch cutoff).
        if in_l2_zone {
            if let Some(stubbed) = text::stub_old(
                &current,
                cfg.old_output_chars,
                cfg.old_head_lines,
                cfg.old_tail_lines,
            ) {
                current = stubbed;
                report.old_outputs_stubbed += 1;
                final_texts.push(current);
                continue;
            }
        }

        // L1b: Long non-file-read output squeezing (build logs, test suites, verbose shell dumps).
        // Recent file reads stay intact so the agent can edit exact lines accurately!
        let is_recent_file_read = !in_l2_zone && matches!(r.action, ToolAction::ReadFile { .. });
        if !is_recent_file_read {
            if let Some(squeezed) = text::squeeze(
                &current,
                cfg.long_output_chars,
                cfg.head_lines,
                cfg.tail_lines,
                cfg.max_important_lines,
                cfg.max_templates,
            ) {
                current = squeezed;
                report.squeezed_results += 1;
            }
        }

        final_texts.push(current);
    }

    // Pass 2: write back modified texts into `body`.
    for (r, new_text) in results.iter().zip(final_texts.into_iter()) {
        report.cleaned_chars += new_text.len();
        if new_text != r.raw_text {
            report.tool_results_modified += 1;
            write_result_text(body, format, r, &new_text);
        }
    }

    // L2c: Fold unsigned old `reasoning_content` (OpenAI/DeepSeek format) before `cutoff_msg`.
    // Never touch Anthropic `thinking` blocks that carry a cryptographic `signature`!
    if cfg.level >= Level::Aggressive && cutoff > 0 {
        let cutoff_msg_idx = results[cutoff - 1].msg_idx;
        fold_unsigned_old_reasoning(body, format, cutoff_msg_idx, &mut report);
    }

    report.chars_saved = report.raw_chars.saturating_sub(report.cleaned_chars);
    // Standard ~4 chars/token heuristic for mixed code & logs.
    report.est_tokens_saved = report.chars_saved / 4;
    report
}

fn compute_l2_cutoff(total: usize, protect_recent: usize, epoch: usize) -> usize {
    let eligible = total.saturating_sub(protect_recent);
    if eligible == 0 {
        return 0;
    }
    let step = epoch.max(1);
    if eligible < step {
        // Not yet reached first epoch boundary.
        0
    } else {
        (eligible / step) * step
    }
}

fn collect_items(body: &Value, format: Format) -> (Vec<CallMeta>, Vec<ResultLoc>) {
    let mut call_map: HashMap<String, CallMeta> = HashMap::new();
    let mut calls_in_order: Vec<CallMeta> = Vec::new();
    let mut results: Vec<ResultLoc> = Vec::new();

    match format {
        Format::Anthropic => {
            let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) else {
                return (calls_in_order, results);
            };
            for (msg_idx, msg) in msgs.iter().enumerate() {
                let Some(blocks) = msg.get("content").and_then(|c| c.as_array()) else {
                    continue;
                };
                for (block_idx, block) in blocks.iter().enumerate() {
                    match block.get("type").and_then(|t| t.as_str()) {
                        Some("tool_use") => {
                            let name = block
                                .get("name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("tool")
                                .to_string();
                            let input = block.get("input").unwrap_or(&Value::Null);
                            let action = classify_tool(&name, input);
                            let meta = CallMeta { name, action };
                            if let Some(id) = block.get("id").and_then(|i| i.as_str()) {
                                call_map.insert(id.to_string(), meta.clone());
                            }
                            calls_in_order.push(meta);
                        }
                        Some("tool_result") => {
                            let call_id = block
                                .get("tool_use_id")
                                .and_then(|i| i.as_str())
                                .map(str::to_string);
                            let is_error = block
                                .get("is_error")
                                .and_then(|e| e.as_bool())
                                .unwrap_or(false);
                            let (tool_name, action) = call_id
                                .as_ref()
                                .and_then(|id| call_map.get(id))
                                .map(|m| (m.name.clone(), m.action.clone()))
                                .unwrap_or_else(|| ("tool".to_string(), ToolAction::Other));

                            if let Some(s) = block.get("content").and_then(|c| c.as_str()) {
                                results.push(ResultLoc {
                                    msg_idx,
                                    block_idx: Some(block_idx),
                                    inner_text_indices: Vec::new(),
                                    tool_name,
                                    action,
                                    is_error,
                                    raw_text: s.to_string(),
                                });
                            } else if let Some(arr) = block.get("content").and_then(|c| c.as_array())
                            {
                                // Only flatten when all elements are text blocks (never clobber images!).
                                let all_text = !arr.is_empty()
                                    && arr.iter().all(|x| {
                                        x.get("type").and_then(|t| t.as_str()) == Some("text")
                                            && x.get("text").and_then(|t| t.as_str()).is_some()
                                    });
                                if all_text {
                                    let joined = arr
                                        .iter()
                                        .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n");
                                    let idxs: Vec<usize> = (0..arr.len()).collect();
                                    results.push(ResultLoc {
                                        msg_idx,
                                        block_idx: Some(block_idx),
                                        inner_text_indices: idxs,
                                        tool_name,
                                        action,
                                        is_error,
                                        raw_text: joined,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        Format::OpenAi => {
            let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) else {
                return (calls_in_order, results);
            };
            for (msg_idx, msg) in msgs.iter().enumerate() {
                if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()) {
                    for tc in tcs {
                        let func = tc.get("function").unwrap_or(&Value::Null);
                        let name = func
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let args_val = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
                            }
                            Some(other) => other.clone(),
                            None => Value::Null,
                        };
                        let action = classify_tool(&name, &args_val);
                        let meta = CallMeta { name, action };
                        if let Some(id) = tc.get("id").and_then(|i| i.as_str()) {
                            call_map.insert(id.to_string(), meta.clone());
                        }
                        calls_in_order.push(meta);
                    }
                }
                if msg.get("role").and_then(|r| r.as_str()) == Some("tool") {
                    let call_id = msg
                        .get("tool_call_id")
                        .and_then(|i| i.as_str())
                        .map(str::to_string);
                    let (tool_name, action) = call_id
                        .as_ref()
                        .and_then(|id| call_map.get(id))
                        .map(|m| (m.name.clone(), m.action.clone()))
                        .unwrap_or_else(|| {
                            let n = msg
                                .get("name")
                                .and_then(|n| n.as_str())
                                .unwrap_or("tool")
                                .to_string();
                            (n, ToolAction::Other)
                        });
                    if let Some(s) = msg.get("content").and_then(|c| c.as_str()) {
                        results.push(ResultLoc {
                            msg_idx,
                            block_idx: None,
                            inner_text_indices: Vec::new(),
                            tool_name,
                            action,
                            is_error: false,
                            raw_text: s.to_string(),
                        });
                    }
                }
            }
        }
        Format::Gemini => {
            let Some(contents) = body.get("contents").and_then(|c| c.as_array()) else {
                return (calls_in_order, results);
            };
            let mut last_by_name: HashMap<String, ToolAction> = HashMap::new();
            for (msg_idx, content) in contents.iter().enumerate() {
                let Some(parts) = content.get("parts").and_then(|p| p.as_array()) else {
                    continue;
                };
                for (block_idx, part) in parts.iter().enumerate() {
                    if let Some(fc) = part.get("functionCall") {
                        let name = fc
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let args = fc.get("args").unwrap_or(&Value::Null);
                        let action = classify_tool(&name, args);
                        last_by_name.insert(name.clone(), action.clone());
                        calls_in_order.push(CallMeta { name, action });
                    } else if let Some(fr) = part.get("functionResponse") {
                        let name = fr
                            .get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or("tool")
                            .to_string();
                        let action = last_by_name.get(&name).cloned().unwrap_or(ToolAction::Other);
                        if let Some(s) = fr
                            .get("response")
                            .and_then(|r| r.get("output").or_else(|| r.get("content")).or_else(|| r.get("result")))
                            .and_then(|v| v.as_str())
                        {
                            results.push(ResultLoc {
                                msg_idx,
                                block_idx: Some(block_idx),
                                inner_text_indices: Vec::new(),
                                tool_name: name,
                                action,
                                is_error: false,
                                raw_text: s.to_string(),
                            });
                        }
                    }
                }
            }
        }
    }

    (calls_in_order, results)
}

fn write_result_text(body: &mut Value, format: Format, loc: &ResultLoc, new_text: &str) {
    match format {
        Format::Anthropic => {
            let Some(block_idx) = loc.block_idx else { return };
            let Some(block) = body
                .get_mut("messages")
                .and_then(|m| m.as_array_mut())
                .and_then(|a| a.get_mut(loc.msg_idx))
                .and_then(|m| m.get_mut("content"))
                .and_then(|c| c.as_array_mut())
                .and_then(|a| a.get_mut(block_idx))
            else {
                return;
            };
            if loc.inner_text_indices.is_empty() {
                block["content"] = Value::String(new_text.to_string());
            } else if let Some(arr) = block.get_mut("content").and_then(|c| c.as_array_mut()) {
                let mut single = serde_json::Map::new();
                single.insert("type".to_string(), Value::String("text".to_string()));
                single.insert("text".to_string(), Value::String(new_text.to_string()));
                arr.clear();
                arr.push(Value::Object(single));
            }
        }
        Format::OpenAi => {
            if let Some(msg) = body
                .get_mut("messages")
                .and_then(|m| m.as_array_mut())
                .and_then(|a| a.get_mut(loc.msg_idx))
            {
                msg["content"] = Value::String(new_text.to_string());
            }
        }
        Format::Gemini => {
            let Some(block_idx) = loc.block_idx else { return };
            if let Some(resp) = body
                .get_mut("contents")
                .and_then(|c| c.as_array_mut())
                .and_then(|a| a.get_mut(loc.msg_idx))
                .and_then(|c| c.get_mut("parts"))
                .and_then(|p| p.as_array_mut())
                .and_then(|a| a.get_mut(block_idx))
                .and_then(|p| p.get_mut("functionResponse"))
                .and_then(|fr| fr.get_mut("response"))
                .and_then(|r| r.as_object_mut())
            {
                for key in ["output", "content", "result"] {
                    if resp.contains_key(key) {
                        resp.insert(key.to_string(), Value::String(new_text.to_string()));
                        break;
                    }
                }
            }
        }
    }
}

fn fold_unsigned_old_reasoning(
    body: &mut Value,
    format: Format,
    cutoff_msg_idx: usize,
    report: &mut CleanReport,
) {
    if format != Format::OpenAi {
        return;
    }
    let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for (idx, msg) in msgs.iter_mut().enumerate() {
        if idx >= cutoff_msg_idx {
            break;
        }
        if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
            if rc.len() > 400 && !rc.starts_with(MARK) {
                let raw_len = rc.len();
                let stub = format!("{MARK} earlier reasoning ({raw_len} chars) elided]");
                report.raw_chars += raw_len;
                report.cleaned_chars += stub.len();
                msg["reasoning_content"] = Value::String(stub);
            }
        }
    }
}

fn classify_tool(name: &str, input: &Value) -> ToolAction {
    let lower = name.to_ascii_lowercase();
    let get_str = |keys: &[&str]| -> Option<String> {
        for k in keys {
            if let Some(s) = input.get(*k).and_then(|v| v.as_str()) {
                return Some(s.to_string());
            }
        }
        None
    };

    if matches!(
        lower.as_str(),
        "read" | "read_file" | "view_file" | "cat" | "open_file" | "get_file_contents"
    ) {
        if let Some(path) = get_str(&["file_path", "path", "Path", "target_file", "filename"]) {
            // Only treat full-file reads (without narrow line slices) as replaceable stale reads,
            // unless the whole file was read. If start/offset/limit is set, include slice key!
            let slice_suffix = extract_slice_key(input);
            return ToolAction::ReadFile {
                path: format!("{path}{slice_suffix}"),
            };
        }
    }

    if matches!(
        lower.as_str(),
        "write"
            | "write_file"
            | "edit"
            | "edit_file"
            | "multi_edit"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "create_file"
            | "str_replace_editor"
    ) {
        if let Some(path) = get_str(&["file_path", "path", "Path", "target_file", "filename"]) {
            return ToolAction::WriteFile { path };
        }
    }

    if matches!(
        lower.as_str(),
        "glob" | "grep" | "grep_search" | "find_by_name" | "list_dir" | "search_files"
    ) {
        let target = get_str(&[
            "path",
            "SearchPath",
            "SearchDirectory",
            "directory",
            "pattern",
            "Pattern",
        ])
        .unwrap_or_default();
        return ToolAction::Search { target };
    }

    if matches!(
        lower.as_str(),
        "bash" | "shell" | "run_command" | "execute_command" | "powershell" | "cmd" | "terminal"
    ) {
        if let Some(cmd) = get_str(&["command", "CommandLine", "cmd", "script"]) {
            return ToolAction::Shell { command: cmd };
        }
    }

    ToolAction::Other
}

fn extract_slice_key(input: &Value) -> String {
    let mut parts = Vec::new();
    for k in ["offset", "limit", "StartLine", "EndLine", "start_line", "end_line"] {
        if let Some(v) = input.get(k) {
            if !v.is_null() {
                parts.push(format!("{k}={v}"));
            }
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("#{}", parts.join("&"))
    }
}

fn normalize_path(p: &str) -> String {
    let replaced = p.replace('\\', "/");
    let trimmed = replaced.trim_start_matches("./");
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

fn looks_like_error_exit(s: &str) -> bool {
    // Keep fast and conservative: check first & last 400 bytes for non-zero exit markers.
    let head_end = floor_char_boundary(s, 400);
    let tail_start = ceil_char_boundary(s, s.len().saturating_sub(400));
    for chunk in [&s[..head_end], &s[tail_start..]] {
        let lower = chunk.to_ascii_lowercase();
        for pat in ["exit code: ", "exited with code ", "exit status ", "returncode="] {
            if let Some(pos) = lower.find(pat) {
                let rest = &lower[pos + pat.len()..];
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
                if !digits.is_empty() && digits != "0" {
                    return true;
                }
            }
        }
    }
    false
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn detect_scan_abuse(calls: &[CallMeta]) -> Vec<ScanWarning> {
    let mut warnings = Vec::new();
    let mut seen_warnings: HashSet<String> = HashSet::new();
    let mut read_counts: HashMap<String, (String, usize)> = HashMap::new();

    let mut push_unique = |kind: ScanWarningKind, detail: String| {
        if seen_warnings.insert(detail.clone()) {
            warnings.push(ScanWarning { kind, detail });
        }
    };

    for call in calls {
        match &call.action {
            ToolAction::ReadFile { path } => {
                let base_path = path.split('#').next().unwrap_or(path);
                let norm = normalize_path(base_path);
                let entry = read_counts
                    .entry(norm)
                    .or_insert_with(|| (base_path.to_string(), 0));
                entry.1 += 1;
            }
            ToolAction::Search { target } => {
                if is_root_or_home(target) {
                    push_unique(
                        ScanWarningKind::WideRootScan,
                        format!("Tool '{}' scanned broad root/home path '{}'", call.name, target),
                    );
                }
                if mentions_heavy_dir(target) {
                    push_unique(
                        ScanWarningKind::HeavyDirScan,
                        format!("Tool '{}' targeted heavy directory '{}'", call.name, target),
                    );
                }
            }
            ToolAction::Shell { command } => {
                let low = command.to_ascii_lowercase();
                let is_recursive_scan = low.contains("find / ")
                    || low.contains("find ~")
                    || low.contains("find $home")
                    || low.contains("dir /s c:\\")
                    || low.contains("dir /s d:\\")
                    || (low.contains("get-childitem")
                        && low.contains("-recurse")
                        && (low.contains(" c:\\ ")
                            || low.ends_with(" c:\\")
                            || low.contains("$env:userprofile")
                            || low.contains(" ~")));
                if is_recursive_scan {
                    push_unique(
                        ScanWarningKind::WideRootScan,
                        format!("Shell command performs wide recursive disk scan: '{}'", preview(command)),
                    );
                }
                if (low.contains("grep -r") || low.contains("find ") || low.contains("-recurse"))
                    && mentions_heavy_dir(&low)
                    && !low.contains("exclude")
                    && !low.contains("notmatch")
                {
                    push_unique(
                        ScanWarningKind::HeavyDirScan,
                        format!("Shell scan enters heavy build/vendor directory: '{}'", preview(command)),
                    );
                }
            }
            _ => {}
        }
    }

    let mut repeated: Vec<(String, usize)> = read_counts
        .into_values()
        .filter(|(_, count)| *count >= 3)
        .collect();
    repeated.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (path, count) in repeated {
        push_unique(
            ScanWarningKind::RepeatedFileRead,
            format!("File '{}' was read {} times in this session", path, count),
        );
    }

    warnings
}

fn is_root_or_home(target: &str) -> bool {
    let t = target.trim().replace('\\', "/");
    let low = t.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "/" | "~" | "~/" | "$home" | "%userprofile%" | "c:/" | "d:/" | "/users" | "c:/users"
    )
}

fn mentions_heavy_dir(s: &str) -> bool {
    let norm = s.replace('\\', "/").to_ascii_lowercase();
    for seg in ["node_modules", "/.git", "/target/debug", "/target/release", "/.venv", "/__pycache__"]
    {
        if norm.contains(seg) {
            return true;
        }
    }
    false
}

fn preview(s: &str) -> String {
    let end = floor_char_boundary(s, 80);
    if end < s.len() {
        format!("{}...", &s[..end])
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn anthropic_aggressive_cleans_and_preserves_system_and_errors() {
        let mut cfg = CleanConfig::default();
        cfg.protect_recent = 2;
        cfg.epoch = 2;
        cfg.dedupe_min_chars = 20;
        cfg.old_output_chars = 100;

        let big_file_v1 = (0..50)
            .map(|i| format!("fn line_{i}() {{}}"))
            .collect::<Vec<_>>()
            .join("\n");
        let big_file_v2 = format!("{big_file_v1}\nfn added() {{}}");
        let dup_out = "\x1b[32mtest result: ok. 42 passed; 0 failed\x1b[0m\n".repeat(4);
        let err_out = "Exit code: 1\n".to_string() + &"error detail line\n".repeat(120);

        let mut req = json!({
            "model": "claude-sonnet-4-5",
            "system": "You are a helpful coding assistant. DO NOT TOUCH THIS PREFIX.",
            "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "deep secret signed thought", "signature": "sig_abc123"},
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "src/main.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": big_file_v1}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t2", "name": "bash", "input": {"command": "cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t2", "content": dup_out.clone()}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t3", "name": "read_file", "input": {"path": "src/main.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t3", "content": big_file_v2}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t4", "name": "bash", "input": {"command": "cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t4", "content": dup_out}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t5", "name": "bash", "input": {"command": "cargo build"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t5", "content": err_out.clone()}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t6", "name": "read_file", "input": {"path": "src/lib.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t6", "content": "pub mod a;\n"}
                ]}
            ]
        });

        // total = 6, protect_recent = 2 -> eligible = 4, epoch = 2 -> cutoff = 4 (indices 0..4 in L2 zone, t3=idx 2 <= 4!)
        let rep = clean_request(&mut req, &cfg);
        assert_eq!(rep.format, Some(Format::Anthropic));
        assert_eq!(rep.stale_reads_elided, 1, "t1 read of src/main.rs superseded by t3");
        assert_eq!(rep.deduped_results, 1, "t4 duplicate of t2 deduped");
        assert!(rep.chars_saved > 500);

        // System prompt & signed thinking untouched!
        assert_eq!(
            req["system"].as_str().unwrap(),
            "You are a helpful coding assistant. DO NOT TOUCH THIS PREFIX."
        );
        assert_eq!(
            req["messages"][1]["content"][0]["thinking"].as_str().unwrap(),
            "deep secret signed thought"
        );

        // Error output (t5 = message 10) NEVER truncated!
        let t5_after = req["messages"][10]["content"][0]["content"].as_str().unwrap();
        assert!(t5_after.contains("Exit code: 1"));
        assert!(!t5_after.contains("elided"));
    }

    #[test]
    fn prefix_stays_byte_identical_within_epoch_and_idempotent() {
        let mut cfg = CleanConfig::default();
        cfg.protect_recent = 4;
        cfg.epoch = 4;
        cfg.old_output_chars = 80;

        // Build a conversation of 8 tool turns (eligible = 4 -> cutoff = 4),
        // then append turn 9, 10, 11 (eligible = 5, 6, 7 -> cutoff STAYS 4!).
        let make_conv = |turns: usize| -> Value {
            let mut msgs = vec![json!({"role": "user", "content": "start"})];
            for i in 0..turns {
                let body_txt = (0..20)
                    .map(|k| format!("turn {i} line {k} payload data"))
                    .collect::<Vec<_>>()
                    .join("\n");
                msgs.push(json!({
                    "role": "assistant",
                    "tool_calls": [{
                        "id": format!("call_{i}"),
                        "type": "function",
                        "function": {"name": "shell", "arguments": "{\"command\":\"echo hi\"}"}
                    }]
                }));
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("call_{i}"),
                    "content": body_txt
                }));
            }
            json!({"model": "gpt-4o", "messages": msgs})
        };

        let mut c8 = make_conv(8);
        clean_request(&mut c8, &cfg);
        let c8_once = c8.clone();
        // Idempotency: cleaning an already-cleaned payload produces the exact same JSON!
        clean_request(&mut c8, &cfg);
        assert_eq!(c8, c8_once, "clean_request must be strictly idempotent");

        let prefix_len = c8["messages"].as_array().unwrap().len();
        for turns in [9, 10, 11] {
            let mut cn = make_conv(turns);
            clean_request(&mut cn, &cfg);
            let slice_n = &cn["messages"].as_array().unwrap()[..prefix_len];
            let slice_8 = c8["messages"].as_array().unwrap().as_slice();
            assert_eq!(
                slice_n, slice_8,
                "prefix messages 0..{prefix_len} must stay 100% byte-identical at turn {turns} for prompt cache!"
            );
        }
    }

    #[test]
    fn detects_excessive_disk_scanning() {
        let mut req = json!({
            "model": "claude-sonnet-4-5",
            "system": "sys",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "1", "name": "bash", "input": {"command": "Get-ChildItem -Recurse C:\\"}},
                    {"type": "tool_use", "id": "2", "name": "grep", "input": {"path": "web/node_modules"}},
                    {"type": "tool_use", "id": "3", "name": "read_file", "input": {"path": "a.rs"}},
                    {"type": "tool_use", "id": "4", "name": "read_file", "input": {"path": "a.rs"}},
                    {"type": "tool_use", "id": "5", "name": "read_file", "input": {"path": "a.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "1", "content": "ok"},
                    {"type": "tool_result", "tool_use_id": "2", "content": "ok"},
                    {"type": "tool_result", "tool_use_id": "3", "content": "fn a(){}"},
                    {"type": "tool_result", "tool_use_id": "4", "content": "fn a(){}"},
                    {"type": "tool_result", "tool_use_id": "5", "content": "fn a(){}"}
                ]}
            ]
        });
        let rep = clean_request(&mut req, &CleanConfig::default());
        assert_eq!(rep.scan_warnings.len(), 3);
    }
}
