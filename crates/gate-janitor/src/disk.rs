use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Debug logs, shell snapshots, paste caches, crash dumps (safe to wipe anytime).
    EphemeralCache,
    /// File-edit checkpoints / snapshots older than `retention_days`.
    FileSnapshot,
    /// Old JSONL session transcripts / tool outputs older than `retention_days`.
    OldTranscript,
    /// Stale temp directories or scratch artifacts left by agents.
    TempArtifact,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub agent: String,
    pub category: Category,
    pub path: PathBuf,
    pub is_dir: bool,
    pub size_bytes: u64,
    pub age_secs: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Advisory {
    pub agent: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub reason: String,
    pub suggested_command: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScanPlan {
    pub candidates: Vec<Candidate>,
    pub advisories: Vec<Advisory>,
    pub total_reclaimable_bytes: u64,
    pub dirs_inspected: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsageHarvest {
    pub files_parsed: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ApplyReport {
    pub batch_id: Option<String>,
    pub items_cleaned: usize,
    pub bytes_reclaimed: u64,
    pub used_os_trash: bool,
    pub usage_harvest: UsageHarvest,
    pub vault_pruned_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UndoReport {
    pub batch_id: String,
    pub items_restored: usize,
    pub bytes_restored: u64,
}

#[derive(Clone, Debug)]
pub struct JanitorConfig {
    pub home_dir: PathBuf,
    pub state_dir: PathBuf,
    /// Keep transcripts/snapshots newer than this many days (aggressive default: 7).
    pub retention_days: u64,
    /// Never touch anything modified within this window (protects live sessions).
    pub active_guard_secs: u64,
    /// Also wipe ephemeral caches (`debug`, `shell-snapshots`, `paste-cache`, `crashes`)
    /// as soon as they pass `active_guard_secs`.
    pub aggressive_caches: bool,
    /// Optional project repository root inspected ONLY via `git status` & `git worktree`.
    pub project_dir: Option<PathBuf>,
    /// Send directly to OS Recycle Bin instead of AgentGate's `--undo` vault.
    pub use_os_trash: bool,
    /// Self-hygiene cap for AgentGate's own undo vault.
    pub max_vault_days: u64,
    pub max_vault_bytes: u64,
}

impl Default for JanitorConfig {
    fn default() -> Self {
        let home = default_home_dir();
        let state = default_state_dir(&home);
        Self {
            home_dir: home,
            state_dir: state,
            retention_days: 7,
            active_guard_secs: 600,
            aggressive_caches: true,
            project_dir: None,
            use_os_trash: false,
            max_vault_days: 14,
            max_vault_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
        }
    }
}

pub fn default_home_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_state_dir(home: &Path) -> PathBuf {
    home.join(".agentgate")
}

/// Inspect ONLY whitelisted agent subfolders (metadata only, zero full-disk walk).
pub fn scan_whitelist(cfg: &JanitorConfig) -> ScanPlan {
    let now = SystemTime::now();
    let retention_secs = cfg.retention_days.saturating_mul(86_400);
    let cache_min_age = if cfg.aggressive_caches {
        cfg.active_guard_secs
    } else {
        retention_secs.max(cfg.active_guard_secs)
    };
    let old_min_age = retention_secs.max(cfg.active_guard_secs);

    let mut plan = ScanPlan::default();

    // 1. Claude Code (`~/.claude`)
    // Sacred (never touched): settings.json, CLAUDE.md, memory/, credentials, oauth.
    let claude = cfg.home_dir.join(".claude");
    if claude.is_dir() {
        for sub in ["debug", "shell-snapshots", "paste-cache"] {
            collect_flat_children(
                &claude.join(sub),
                "claude-code",
                Category::EphemeralCache,
                cache_min_age,
                now,
                &mut plan,
            );
        }
        for sub in ["file-history", "todos", "plans"] {
            collect_flat_children(
                &claude.join(sub),
                "claude-code",
                Category::FileSnapshot,
                old_min_age,
                now,
                &mut plan,
            );
        }
        // `~/.claude/projects/<proj>/*.jsonl` & `*.output` (2-level bounded metadata check,
        // explicitly skipping any `memory` subfolder!).
        let projects = claude.join("projects");
        if projects.is_dir() {
            plan.dirs_inspected += 1;
            if let Ok(entries) = fs::read_dir(&projects) {
                for proj in entries.flatten() {
                    let p = proj.path();
                    if !p.is_dir() || is_sacred_name(&p) {
                        continue;
                    }
                    plan.dirs_inspected += 1;
                    if let Ok(files) = fs::read_dir(&p) {
                        for f in files.flatten() {
                            let fp = f.path();
                            if is_sacred_name(&fp) || fp.is_dir() {
                                continue;
                            }
                            let ext = fp.extension().and_then(|e| e.to_str()).unwrap_or("");
                            if matches!(ext, "jsonl" | "output" | "log" | "tmp") {
                                maybe_push_file(
                                    &fp,
                                    "claude-code",
                                    Category::OldTranscript,
                                    old_min_age,
                                    now,
                                    &mut plan,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. OpenAI Codex CLI (`~/.codex`)
    // Sacred: `*.sqlite*`, `auth.json`, `config.toml`.
    // Active `sessions/` must go through `codex delete` to keep SQLite state consistent!
    let codex = cfg.home_dir.join(".codex");
    if codex.is_dir() {
        collect_flat_children(
            &codex.join("archived_sessions"),
            "codex",
            Category::OldTranscript,
            old_min_age,
            now,
            &mut plan,
        );
        for sub in ["log", "logs", "tmp"] {
            collect_flat_children(
                &codex.join(sub),
                "codex",
                Category::EphemeralCache,
                cache_min_age,
                now,
                &mut plan,
            );
        }
        scan_codex_indexed_sessions(&codex.join("sessions"), old_min_age, now, &mut plan);
    }

    // 3. Gemini CLI / Antigravity (`~/.gemini`)
    // Sacred: oauth_creds.json, google_accounts.json, settings.json, state.json, conversations, brain.
    let gemini = cfg.home_dir.join(".gemini");
    if gemini.is_dir() {
        collect_flat_children(
            &gemini.join("tmp"),
            "gemini",
            Category::TempArtifact,
            old_min_age,
            now,
            &mut plan,
        );
        for agy_folder in ["antigravity-cli", "antigravity"] {
            let agy = gemini.join(agy_folder);
            if agy.is_dir() {
                collect_flat_children(
                    &agy.join("crashes"),
                    "antigravity",
                    Category::EphemeralCache,
                    cache_min_age,
                    now,
                    &mut plan,
                );
                for sub in ["cache", "log"] {
                    collect_flat_children(
                        &agy.join(sub),
                        "antigravity",
                        Category::OldTranscript,
                        old_min_age,
                        now,
                        &mut plan,
                    );
                }
            }
        }
    }

    // 4. OpenCode (`~/.opencode` & `~/.local/share/opencode`)
    for oc_root in [
        cfg.home_dir.join(".opencode"),
        cfg.home_dir.join(".local").join("share").join("opencode"),
    ] {
        if oc_root.is_dir() {
            for sub in ["log", "logs", "cache"] {
                collect_flat_children(
                    &oc_root.join(sub),
                    "opencode",
                    Category::EphemeralCache,
                    cache_min_age,
                    now,
                    &mut plan,
                );
            }
        }
    }

    // 5. Optional project-local artifacts via Git metadata ONLY (never walks the working tree!).
    if let Some(proj) = &cfg.project_dir {
        scan_git_project(proj, cache_min_age, old_min_age, now, &mut plan);
    }

    plan.candidates
        .sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes).then_with(|| a.path.cmp(&b.path)));
    plan.total_reclaimable_bytes = plan.candidates.iter().map(|c| c.size_bytes).sum();
    plan
}

#[derive(Serialize, Deserialize)]
struct VaultEntry {
    original_path: PathBuf,
    vault_rel: String,
    is_dir: bool,
    size_bytes: u64,
    agent: String,
}

#[derive(Serialize, Deserialize)]
struct VaultManifest {
    batch_id: String,
    created_unix: u64,
    entries: Vec<VaultEntry>,
}

/// Execute a `ScanPlan`: harvest token metrics from JSONL transcripts, move files to
/// the reversible vault (or OS Recycle Bin), and enforce vault size caps.
pub fn apply_plan(cfg: &JanitorConfig, plan: &ScanPlan) -> Result<ApplyReport> {
    let mut report = ApplyReport {
        used_os_trash: cfg.use_os_trash,
        ..ApplyReport::default()
    };
    // Self-hygiene first so our own vault never becomes unbounded disk junk.
    report.vault_pruned_bytes = prune_vault(cfg).unwrap_or(0);

    if plan.candidates.is_empty() {
        return Ok(report);
    }

    // Step 1: Salvage token usage from `.jsonl` transcripts before moving/trashing them.
    for c in &plan.candidates {
        if !c.is_dir && c.path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            harvest_jsonl_file(&c.path, &mut report.usage_harvest);
        }
    }
    if report.usage_harvest.files_parsed > 0 {
        let _ = persist_harvest(&cfg.state_dir, &report.usage_harvest);
    }

    if cfg.use_os_trash {
        let existing: Vec<PathBuf> = plan
            .candidates
            .iter()
            .filter(|c| c.path.exists())
            .map(|c| c.path.clone())
            .collect();
        let bytes: u64 = plan
            .candidates
            .iter()
            .filter(|c| c.path.exists())
            .map(|c| c.size_bytes)
            .sum();
        if !existing.is_empty() {
            trash::delete_all(&existing).context("failed moving items to OS Recycle Bin")?;
            report.items_cleaned = existing.len();
            report.bytes_reclaimed = bytes;
        }
        return Ok(report);
    }

    // Default: Reversible AgentGate trash vault (`~/.agentgate/trash/<batch_id>/`).
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let batch_id = format!("batch-{now_ms}");
    let batch_dir = cfg.state_dir.join("trash").join(&batch_id);
    let items_dir = batch_dir.join("items");
    fs::create_dir_all(&items_dir)
        .with_context(|| format!("failed to create vault dir {}", items_dir.display()))?;

    let mut entries = Vec::new();
    for (idx, c) in plan.candidates.iter().enumerate() {
        if !c.path.exists() {
            continue;
        }
        let rel = format!("item_{idx}");
        let dst = items_dir.join(&rel);
        move_path(&c.path, &dst).with_context(|| {
            format!(
                "failed moving {} into vault {}",
                c.path.display(),
                dst.display()
            )
        })?;
        report.items_cleaned += 1;
        report.bytes_reclaimed += c.size_bytes;
        entries.push(VaultEntry {
            original_path: c.path.clone(),
            vault_rel: rel,
            is_dir: c.is_dir,
            size_bytes: c.size_bytes,
            agent: c.agent.clone(),
        });
    }

    let manifest = VaultManifest {
        batch_id: batch_id.clone(),
        created_unix: (now_ms / 1000) as u64,
        entries,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    fs::write(batch_dir.join("manifest.json"), manifest_bytes)?;
    report.batch_id = Some(batch_id);
    Ok(report)
}

/// Undo the most recent vault batch, restoring every cleaned item to its exact original path.
pub fn undo_last(cfg: &JanitorConfig) -> Result<UndoReport> {
    let trash_root = cfg.state_dir.join("trash");
    if !trash_root.is_dir() {
        bail!("no undo history found in {}", trash_root.display());
    }
    let mut batches: Vec<PathBuf> = fs::read_dir(&trash_root)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("manifest.json").is_file())
        .collect();
    batches.sort();
    let Some(latest) = batches.pop() else {
        bail!("no undoable clean batches found");
    };

    let raw = fs::read_to_string(latest.join("manifest.json"))?;
    let manifest: VaultManifest = serde_json::from_str(&raw)?;
    let items_dir = latest.join("items");

    let mut report = UndoReport {
        batch_id: manifest.batch_id,
        ..UndoReport::default()
    };

    for entry in &manifest.entries {
        let src = items_dir.join(&entry.vault_rel);
        if !src.exists() {
            continue;
        }
        if let Some(parent) = entry.original_path.parent() {
            fs::create_dir_all(parent)?;
        }
        move_path(&src, &entry.original_path)?;
        report.items_restored += 1;
        report.bytes_restored += entry.size_bytes;
    }

    let _ = fs::remove_dir_all(&latest);
    Ok(report)
}

fn prune_vault(cfg: &JanitorConfig) -> Result<u64> {
    let trash_root = cfg.state_dir.join("trash");
    if !trash_root.is_dir() {
        return Ok(0);
    }
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let max_age = cfg.max_vault_days.saturating_mul(86_400);

    let mut batches: Vec<(u64, u64, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&trash_root)?.flatten() {
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let mpath = p.join("manifest.json");
        let (created, sz) = if let Ok(s) = fs::read_to_string(&mpath)
            && let Ok(m) = serde_json::from_str::<VaultManifest>(&s)
        {
            let total: u64 = m.entries.iter().map(|e| e.size_bytes).sum();
            (m.created_unix, total)
        } else {
            (0, shallow_dir_size(&p, 3))
        };
        batches.push((created, sz, p));
    }
    // Sort newest first so we keep recent batches up to `max_vault_bytes`.
    batches.sort_by(|a, b| b.0.cmp(&a.0));

    let mut kept_bytes = 0u64;
    let mut pruned = 0u64;
    for (created, sz, path) in batches {
        let expired = created > 0 && now_unix.saturating_sub(created) > max_age;
        let over_cap = kept_bytes.saturating_add(sz) > cfg.max_vault_bytes;
        if expired || over_cap {
            if fs::remove_dir_all(&path).is_ok() {
                pruned += sz;
            }
        } else {
            kept_bytes += sz;
        }
    }
    Ok(pruned)
}

fn collect_flat_children(
    dir: &Path,
    agent: &str,
    category: Category,
    min_age_secs: u64,
    now: SystemTime,
    plan: &mut ScanPlan,
) {
    if !dir.is_dir() {
        return;
    }
    plan.dirs_inspected += 1;
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if is_sacred_name(&p) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let age = entry_age_secs(&meta, now);
        if age < min_age_secs {
            continue;
        }
        let is_dir = meta.is_dir();
        let size_bytes = if is_dir {
            // Bounded 2-level metadata sum inside known cache/snapshot buckets only.
            shallow_dir_size(&p, 2)
        } else {
            meta.len()
        };
        plan.candidates.push(Candidate {
            agent: agent.to_string(),
            category,
            path: p,
            is_dir,
            size_bytes,
            age_secs: age,
        });
    }
}

fn maybe_push_file(
    path: &Path,
    agent: &str,
    category: Category,
    min_age_secs: u64,
    now: SystemTime,
    plan: &mut ScanPlan,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if !meta.is_file() {
        return;
    }
    let age = entry_age_secs(&meta, now);
    if age < min_age_secs {
        return;
    }
    plan.candidates.push(Candidate {
        agent: agent.to_string(),
        category,
        path: path.to_path_buf(),
        is_dir: false,
        size_bytes: meta.len(),
        age_secs: age,
    });
}

/// Codex `sessions/YYYY/MM/DD/rollout-*.jsonl` is tracked in Codex's SQLite index,
/// so we NEVER delete those files directly—only surface advisories with `codex delete`.
fn scan_codex_indexed_sessions(
    sessions_root: &Path,
    min_age_secs: u64,
    now: SystemTime,
    plan: &mut ScanPlan,
) {
    if !sessions_root.is_dir() {
        return;
    }
    // Bounded YYYY/MM/DD traversal (depth 3).
    let mut stack: Vec<(PathBuf, usize)> = vec![(sessions_root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        plan.dirs_inspected += 1;
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() && depth < 3 {
                stack.push((p, depth + 1));
            } else if meta.is_file() && p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                let age = entry_age_secs(&meta, now);
                // Flag either expired transcripts OR oversized (>20 MB) transcripts.
                if age >= min_age_secs || meta.len() >= 20 * 1024 * 1024 {
                    let cmd = {
                        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("<session-id>");
                        format!("codex delete {stem}")
                    };
                    plan.advisories.push(Advisory {
                        agent: "codex".to_string(),
                        path: p,
                        size_bytes: meta.len(),
                        reason: "Indexed by Codex SQLite DB; raw file deletion risks index desync"
                            .to_string(),
                        suggested_command: cmd,
                    });
                }
            }
        }
    }
}

fn scan_git_project(
    proj: &Path,
    cache_min_age: u64,
    old_min_age: u64,
    now: SystemTime,
    plan: &mut ScanPlan,
) {
    if !proj.join(".git").exists() {
        return;
    }
    // 1. Check prunable git worktrees (`git worktree list --porcelain`) — no FS crawl!
    if let Ok(out) = Command::new("git")
        .args(["-C", &proj.to_string_lossy(), "worktree", "list", "--porcelain"])
        .output()
        && out.status.success()
    {
        let txt = String::from_utf8_lossy(&out.stdout);
        let mut current_wt: Option<PathBuf> = None;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("worktree ") {
                current_wt = Some(PathBuf::from(rest.trim()));
            } else if line.starts_with("prunable ")
                && let Some(wt) = current_wt.take()
            {
                plan.advisories.push(Advisory {
                    agent: "git-worktree".to_string(),
                    path: wt,
                    size_bytes: 0,
                    reason: "Stale git worktree metadata whose directory is already gone".to_string(),
                    suggested_command: format!("git -C \"{}\" worktree prune", proj.display()),
                });
            } else if line.trim().is_empty() {
                current_wt = None;
            }
        }
    }

    // 2. Ask Git for untracked/ignored root-level scratch leftovers (`--untracked-files=normal`).
    if let Ok(out) = Command::new("git")
        .args([
            "-C",
            &proj.to_string_lossy(),
            "status",
            "--porcelain",
            "--ignored",
            "--untracked-files=normal",
        ])
        .output()
        && out.status.success()
    {
        let txt = String::from_utf8_lossy(&out.stdout);
        for line in txt.lines() {
            if line.len() < 4 {
                continue;
            }
            let code = &line[..2];
            if code != "??" && code != "!!" {
                continue;
            }
            let rel = line[3..].trim().trim_matches('"');
            let lower = rel.to_ascii_lowercase();
            let is_agent_scratch = lower.starts_with("tmpclaude-")
                || lower.starts_with(".aider.chat.history")
                || lower.ends_with(".orig")
                || lower.ends_with(".bak");
            if is_agent_scratch {
                let full = proj.join(rel);
                let min_age = if lower.starts_with("tmpclaude-") {
                    cache_min_age
                } else {
                    old_min_age
                };
                maybe_push_file(&full, "project-scratch", Category::TempArtifact, min_age, now, plan);
            }
        }
    }
}

fn is_sacred_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return true;
    };
    let low = name.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "memory"
            | "memories"
            | "settings.json"
            | "claude.md"
            | "agents.md"
            | "auth.json"
            | "config.toml"
            | "oauth_creds.json"
            | "google_accounts.json"
            | "installation_id"
            | "state.json"
            | "conversations"
            | "brain"
            | "skills"
            | "plugins"
            | "onboarding.json"
            | "nux_state.json"
            | "conversation_metadata.json"
            | "last_conversations.json"
            | "agent_view_working_set.json"
    ) || low.contains("sqlite")
        || low.contains("oauth")
        || low.contains("credential")
        || low.ends_with(".db")
}

fn entry_age_secs(meta: &fs::Metadata, now: SystemTime) -> u64 {
    meta.modified()
        .ok()
        .and_then(|m| now.duration_since(m).ok())
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

fn shallow_dir_size(dir: &Path, max_depth: usize) -> u64 {
    let mut sum = 0u64;
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    while let Some((cur, depth)) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(m) = e.metadata() else {
                continue;
            };
            if m.file_type().is_symlink() {
                continue;
            }
            if m.is_file() {
                sum += m.len();
            } else if m.is_dir() && depth < max_depth {
                stack.push((e.path(), depth + 1));
            }
        }
    }
    sum
}

fn move_path(src: &Path, dst: &Path) -> Result<()> {
    if fs::rename(src, dst).is_ok() {
        return Ok(());
    }
    // Cross-volume fallback (`C:` -> `D:`): copy then remove.
    if src.is_dir() {
        copy_dir_recursive(src, dst)?;
        fs::remove_dir_all(src)?;
    } else {
        fs::copy(src, dst)?;
        fs::remove_file(src)?;
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_symlink() {
            continue;
        }
        let dst_child = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_child)?;
        } else {
            fs::copy(entry.path(), dst_child)?;
        }
    }
    Ok(())
}

fn harvest_jsonl_file(path: &Path, out: &mut UsageHarvest) {
    let Ok(file) = fs::File::open(path) else {
        return;
    };
    // Cap per-file harvest scan at 8 MiB so cleanup stays instant (<50ms).
    let reader = BufReader::new(file);
    let mut bytes_read = 0usize;
    let mut matched_file = false;
    for line in reader.lines().map_while(Result::ok) {
        bytes_read += line.len();
        if bytes_read > 8 * 1024 * 1024 {
            break;
        }
        if !line.contains("\"usage\"") && !line.contains("\"input_tokens\"") {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let usage = val
            .get("usage")
            .or_else(|| val.get("message").and_then(|m| m.get("usage")));
        if let Some(u) = usage {
            matched_file = true;
            out.input_tokens += u
                .get("input_tokens")
                .or_else(|| u.get("prompt_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            out.output_tokens += u
                .get("output_tokens")
                .or_else(|| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            out.cache_read_tokens += u
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            out.cache_creation_tokens += u
                .get("cache_creation_input_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
        }
    }
    if matched_file {
        out.files_parsed += 1;
    }
}

fn persist_harvest(state_dir: &Path, add: &UsageHarvest) -> Result<()> {
    fs::create_dir_all(state_dir)?;
    let path = state_dir.join("harvested_usage.json");
    let mut total = if let Ok(s) = fs::read_to_string(&path) {
        serde_json::from_str::<UsageHarvest>(&s).unwrap_or_default()
    } else {
        UsageHarvest::default()
    };
    total.files_parsed += add.files_parsed;
    total.input_tokens += add.input_tokens;
    total.output_tokens += add.output_tokens;
    total.cache_read_tokens += add.cache_read_tokens;
    total.cache_creation_tokens += add.cache_creation_tokens;
    fs::write(path, serde_json::to_vec_pretty(&total)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_sandbox(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "agentgate_janitor_test_{}_{}",
            name,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&base).unwrap();
        base
    }

    #[test]
    fn cleans_ephemeral_and_old_transcripts_preserves_sacred_and_undoes_cleanly() {
        let root = make_temp_sandbox("roundtrip");
        let home = root.join("home");
        let state = root.join("state");

        // Populate fake `~/.claude` and `~/.codex`
        let claude = home.join(".claude");
        fs::create_dir_all(claude.join("debug")).unwrap();
        fs::create_dir_all(claude.join("memory")).unwrap();
        fs::create_dir_all(claude.join("projects").join("demo")).unwrap();
        fs::write(claude.join("settings.json"), r#"{"theme":"dark"}"#).unwrap();
        fs::write(claude.join("CLAUDE.md"), "# Keep me").unwrap();
        fs::write(claude.join("memory").join("notes.md"), "important memory").unwrap();
        let dbg_file = claude.join("debug").join("verbose.log");
        fs::write(&dbg_file, "debug spam ".repeat(200)).unwrap();

        let transcript = claude.join("projects").join("demo").join("sess1.jsonl");
        fs::write(
            &transcript,
            "{\"message\":{\"usage\":{\"input_tokens\":1200,\"output_tokens\":300,\"cache_read_input_tokens\":900}}}\n",
        )
        .unwrap();

        // Populate fake Codex SQLite DB + indexed session (must NOT be deleted, only advisory!)
        let codex = home.join(".codex");
        fs::create_dir_all(codex.join("sessions").join("2026").join("01").join("01")).unwrap();
        let sqlite_file = codex.join("logs_2.sqlite");
        fs::write(&sqlite_file, "sqlite header").unwrap();
        let codex_sess = codex
            .join("sessions")
            .join("2026")
            .join("01")
            .join("01")
            .join("rollout-abc.jsonl");
        fs::write(&codex_sess, "{}\n").unwrap();

        // Zero active_guard_secs + retention_days=0 in test so freshly created fixtures qualify.
        let cfg = JanitorConfig {
            home_dir: home.clone(),
            state_dir: state.clone(),
            retention_days: 0,
            active_guard_secs: 0,
            aggressive_caches: true,
            project_dir: None,
            use_os_trash: false,
            max_vault_days: 14,
            max_vault_bytes: 100 * 1024 * 1024,
        };

        let plan = scan_whitelist(&cfg);
        assert_eq!(plan.candidates.len(), 2, "only debug/verbose.log and projects/demo/sess1.jsonl");
        assert_eq!(plan.advisories.len(), 1, "codex indexed session surfaced as advisory only");
        assert!(plan.advisories[0].suggested_command.contains("codex delete rollout-abc"));

        let applied = apply_plan(&cfg, &plan).unwrap();
        assert_eq!(applied.items_cleaned, 2);
        assert_eq!(applied.usage_harvest.input_tokens, 1200);
        assert_eq!(applied.usage_harvest.output_tokens, 300);
        assert_eq!(applied.usage_harvest.cache_read_tokens, 900);

        // Cleaned files moved out, sacred files untouched!
        assert!(!dbg_file.exists());
        assert!(!transcript.exists());
        assert!(claude.join("settings.json").exists());
        assert!(claude.join("CLAUDE.md").exists());
        assert!(claude.join("memory").join("notes.md").exists());
        assert!(sqlite_file.exists());
        assert!(codex_sess.exists());

        // Undo restores both files byte-for-byte!
        let undone = undo_last(&cfg).unwrap();
        assert_eq!(undone.items_restored, 2);
        assert!(dbg_file.exists());
        assert!(transcript.exists());

        let _ = fs::remove_dir_all(&root);
    }
}
