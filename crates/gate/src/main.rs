use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use gate::config::GatewayConfig;
use gate::pricing::lookup_price;
use gate::proxy::{GatewayState, build_router};
use gate::stats::{StatsSnapshot, StatsStore};
use gate::tui::{fmt_bytes, run_top};
use gate::watcher::{poll_once, spawn_live_session_watcher};
use gate_clean::{CleanConfig, Level, clean_request};
use gate_janitor::{
    JanitorConfig, apply_plan, default_home_dir, default_state_dir, find_orphan_processes,
    kill_pid, scan_whitelist, undo_last,
};

#[derive(Parser)]
#[command(
    name = "gate",
    version,
    about = "AgentGate: High-performance multi-model gateway + aggressive context & disk garbage cleaner (zero full-disk scan)"
)]
struct Cli {
    /// Optional path to `agentgate.toml` or `claude-code-router` `config.json`.
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the local multi-model gateway (Anthropic <-> OpenAI <-> Gemini/DeepSeek/Ollama).
    Serve {
        /// Override listen address (`host:port`).
        #[arg(short, long)]
        listen: Option<String>,
        /// Context cleaning level (`off`, `safe`, `normal`, `aggressive`).
        #[arg(long)]
        clean_level: Option<Level>,
        /// Skip automatic startup whitelist disk sweep.
        #[arg(long)]
        no_startup_clean: bool,
    },
    /// Open the live Ratatui dashboard (auto-starts the gateway listener if not already running!).
    Top {
        /// Gateway address to bind/poll.
        #[arg(short, long)]
        addr: Option<String>,
        /// Viewer-only mode: do not auto-start an embedded listener if port is free.
        #[arg(long)]
        no_serve: bool,
    },
    /// Launch any CLI agent pre-wired to AgentGate (`gate run codex`, `gate run claude`, etc.).
    Run {
        /// Agent command and arguments to execute.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        command: Vec<String>,
    },
    /// Print cumulative gateway & context-cleaning statistics.
    Stats {
        /// Reset stored statistics.
        #[arg(long)]
        reset: bool,
    },
    /// Clean known agent disk garbage (whitelist-only, never scans your drive, reversible).
    Clean {
        /// Actually move items (omit to preview dry-run plan first).
        #[arg(long)]
        apply: bool,
        /// Undo the most recent `--apply` batch from AgentGate's vault.
        #[arg(long)]
        undo: bool,
        /// Keep transcripts/snapshots newer than N days (aggressive default: 7).
        #[arg(long, default_value_t = 7)]
        days: u64,
        /// Optional git project directory to check via `git status` & `git worktree` (zero tree crawl).
        #[arg(long)]
        project: Option<PathBuf>,
        /// Move directly to OS Recycle Bin instead of AgentGate's `--undo` vault.
        #[arg(long)]
        system_trash: bool,
    },
    /// List (or terminate) orphaned MCP server & agent background processes.
    Ps {
        /// Kill a specific orphaned process PID.
        #[arg(long)]
        kill: Option<u32>,
        /// Kill all detected orphaned MCP/agent processes.
        #[arg(long)]
        kill_all: bool,
    },
    /// Test context garbage cleaning offline on a captured JSON request file.
    CheckContext {
        /// Path to an Anthropic / OpenAI / Gemini request JSON file.
        file: PathBuf,
        /// Cleaning level (`safe`, `normal`, `aggressive`).
        #[arg(long, default_value = "aggressive")]
        level: Level,
        /// Write cleaned JSON payload to this file.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Generate a starter `agentgate.toml` configuration file.
    Init {
        /// Target file path.
        #[arg(short, long, default_value = "agentgate.toml")]
        out: PathBuf,
        /// Overwrite existing file.
        #[arg(long)]
        force: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let home = default_home_dir();
    let state_dir = default_state_dir(&home);
    let (mut cfg, loaded_from) = GatewayConfig::load(cli.config.as_deref(), &home)?;

    let cmd = cli.cmd.unwrap_or(Commands::Top {
        addr: None,
        no_serve: false,
    });

    match cmd {
        Commands::Serve {
            listen,
            clean_level,
            no_startup_clean,
        } => {
            if let Some(l) = listen {
                cfg.listen = l;
            }
            if let Some(lvl) = clean_level {
                cfg.clean.level = lvl;
            }
            let stats = Arc::new(StatsStore::load_or_new(&state_dir));

            if cfg.auto_clean_disk_on_start && !no_startup_clean {
                let jcfg = JanitorConfig {
                    home_dir: home.clone(),
                    state_dir: state_dir.clone(),
                    retention_days: cfg.disk_retention_days,
                    ..JanitorConfig::default()
                };
                let plan = scan_whitelist(&jcfg);
                if !plan.candidates.is_empty()
                    && let Ok(rep) = apply_plan(&jcfg, &plan)
                {
                    stats.record_disk_reclaimed(rep.bytes_reclaimed);
                    println!(
                        "[startup-clean] Reclaimed {} across {} agent cache/old files (undo: `gate clean --undo`)",
                        fmt_bytes(rep.bytes_reclaimed),
                        rep.items_cleaned
                    );
                }
            }

            let listen_addr = cfg.listen.clone();
            let clean_lvl = cfg.clean.level;
            spawn_live_session_watcher(home.clone(), stats.clone());
            let state = GatewayState::new(cfg, stats)?;
            let app = build_router(state);

            let listener = tokio::net::TcpListener::bind(&listen_addr)
                .await
                .with_context(|| format!("failed binding {listen_addr}"))?;

            println!("AgentGate listening on http://{listen_addr}");
            if let Some(src) = loaded_from {
                println!("  Config      : {}", src.display());
            } else {
                println!("  Config      : built-in defaults (run `gate init` to customize)");
            }
            println!("  Clean level : {:?} (override via GATE_CLEAN=safe)", clean_lvl);
            println!("  Connect your agents (no certs needed):");
            println!("    Claude Code : set ANTHROPIC_BASE_URL=http://{listen_addr}");
            println!("    Codex/OAI   : set OPENAI_BASE_URL=http://{listen_addr}/v1");
            println!("  Dashboard   : run `gate top` in another terminal");

            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
        }

        Commands::Top { addr, no_serve } => {
            let addr = addr.unwrap_or_else(|| cfg.listen.clone());
            cfg.listen = addr.clone();
            if !no_serve
                && let Ok(listener) = tokio::net::TcpListener::bind(&addr).await
            {
                let stats = Arc::new(StatsStore::load_or_new(&state_dir));
                spawn_live_session_watcher(home.clone(), stats.clone());
                let state = GatewayState::new(cfg.clone(), stats)?;
                let app = build_router(state);
                tokio::spawn(async move {
                    let _ = axum::serve(listener, app).await;
                });
            }
            let jcfg = JanitorConfig {
                home_dir: home,
                state_dir: state_dir.clone(),
                retention_days: cfg.disk_retention_days,
                ..JanitorConfig::default()
            };
            run_top(&addr, &state_dir, jcfg).await?;
        }

        Commands::Run { command } => {
            let addr = cfg.listen.clone();
            if let Ok(listener) = tokio::net::TcpListener::bind(&addr).await {
                let stats = Arc::new(StatsStore::load_or_new(&state_dir));
                let state = GatewayState::new(cfg.clone(), stats)?;
                let app = build_router(state);
                tokio::spawn(async move {
                    let _ = axum::serve(listener, app).await;
                });
                eprintln!("[agentgate] Started embedded gateway on http://{addr}");
            } else {
                eprintln!("[agentgate] Routing through active gateway on http://{addr}");
            }

            let status = std::process::Command::new(&command[0])
                .args(&command[1..])
                .env("ANTHROPIC_BASE_URL", format!("http://{addr}"))
                .env("OPENAI_BASE_URL", format!("http://{addr}/v1"))
                .env("GEMINI_API_BASE_URL", format!("http://{addr}/v1beta"))
                .status()
                .with_context(|| format!("failed launching '{}'", command[0]))?;
            std::process::exit(status.code().unwrap_or(1));
        }

        Commands::Stats { reset } => {
            let store = StatsStore::load_or_new(&state_dir);
            if reset {
                store.reset();
                println!("AgentGate telemetry reset.");
                return Ok(());
            }
            let _ = poll_once(&home, &store);
            let snap: StatsSnapshot = store.snapshot();
            println!("=== AgentGate Telemetry ===");
            println!(
                "Requests         : {} ({} errors, {} failovers)",
                snap.total_requests, snap.total_errors, snap.total_failovers
            );
            println!(
                "Context Cleaned  : {} tokens saved ({:.1}% tool-output reduction)",
                snap.total_tokens_saved,
                snap.context_reduction_pct()
            );
            println!(
                "Prompt Cache Hit : {:.1}% ({} cached / {} uncached input tokens)",
                snap.cache_hit_pct(),
                snap.total_cache_read_tokens,
                snap.total_input_tokens
            );
            println!(
                "Spend & Savings  : ${:.4} spent | ~${:.4} saved by context cleaning",
                snap.total_cost_usd, snap.total_saved_usd
            );
            println!(
                "Disk Reclaimed   : {}",
                fmt_bytes(snap.disk_bytes_reclaimed)
            );
            if !snap.by_model.is_empty() {
                println!("\nPer-Model Breakdown:");
                for (model, m) in &snap.by_model {
                    println!(
                        "  {:<32} {:>5} reqs | -{:>7} tok | cache {:>8} | ${:.4}",
                        model, m.requests, m.cleaned_tokens_saved, m.cache_read_tokens, m.cost_usd
                    );
                }
            }
            if !snap.scan_alerts.is_empty() {
                println!("\nAnti-Scan Alerts:");
                for a in snap.scan_alerts.iter().take(10) {
                    println!("  ! {a}");
                }
            }
        }

        Commands::Clean {
            apply,
            undo,
            days,
            project,
            system_trash,
        } => {
            let jcfg = JanitorConfig {
                home_dir: home,
                state_dir: state_dir.clone(),
                retention_days: days,
                project_dir: project,
                use_os_trash: system_trash,
                ..JanitorConfig::default()
            };

            if undo {
                let rep = undo_last(&jcfg)?;
                println!(
                    "Restored {} items ({}) from batch {}",
                    rep.items_restored,
                    fmt_bytes(rep.bytes_restored),
                    rep.batch_id
                );
                return Ok(());
            }

            let plan = scan_whitelist(&jcfg);
            println!(
                "Whitelist metadata check inspected {} agent dirs (zero full-disk scan).",
                plan.dirs_inspected
            );

            if plan.candidates.is_empty() {
                println!("No agent disk garbage matched (retention: {days} days).");
            } else {
                println!(
                    "Found {} cleanable items ({}):",
                    plan.candidates.len(),
                    fmt_bytes(plan.total_reclaimable_bytes)
                );
                for c in plan.candidates.iter().take(25) {
                    println!(
                        "  [{:<12}] {:>10}  ({:>3}d old)  {}",
                        c.agent,
                        fmt_bytes(c.size_bytes),
                        c.age_secs / 86_400,
                        c.path.display()
                    );
                }
                if plan.candidates.len() > 25 {
                    println!("  ... and {} more items", plan.candidates.len() - 25);
                }
            }

            if !plan.advisories.is_empty() {
                println!("\nProtected / Official-CLI Advisories (not auto-deleted):");
                for adv in plan.advisories.iter().take(10) {
                    println!(
                        "  [{}] {} ({}) -> run `{}`",
                        adv.agent,
                        adv.path.display(),
                        fmt_bytes(adv.size_bytes),
                        adv.suggested_command
                    );
                }
            }

            if apply && !plan.candidates.is_empty() {
                let rep = apply_plan(&jcfg, &plan)?;
                let store = StatsStore::load_or_new(&state_dir);
                store.record_disk_reclaimed(rep.bytes_reclaimed);
                println!(
                    "\nCleaned {} items, reclaimed {}.",
                    rep.items_cleaned,
                    fmt_bytes(rep.bytes_reclaimed)
                );
                if rep.usage_harvest.files_parsed > 0 {
                    println!(
                        "Salvaged token metrics from {} JSONL transcripts before removal (in={}, out={}, cached={}).",
                        rep.usage_harvest.files_parsed,
                        rep.usage_harvest.input_tokens,
                        rep.usage_harvest.output_tokens,
                        rep.usage_harvest.cache_read_tokens
                    );
                }
                if !rep.used_os_trash {
                    println!("Undo anytime with: `gate clean --undo`");
                }
            } else if !plan.candidates.is_empty() {
                println!("\nDry-run only. Re-run with `gate clean --apply` to clean.");
            }
        }

        Commands::Ps { kill, kill_all } => {
            if let Some(pid) = kill {
                if kill_pid(pid) {
                    println!("Terminated PID {pid}.");
                } else {
                    println!("Could not terminate PID {pid} (not found or permission denied).");
                }
                return Ok(());
            }
            let orphans = find_orphan_processes();
            if orphans.is_empty() {
                println!("No orphaned MCP servers or abandoned agent subprocesses detected.");
                return Ok(());
            }
            println!("Detected {} orphaned agent/MCP process(es):", orphans.len());
            for p in &orphans {
                println!(
                    "  PID {:<7} {:<14} {:>8}  up {:>5}s  {}",
                    p.pid,
                    format!("{:?}", p.kind),
                    fmt_bytes(p.memory_bytes),
                    p.run_time_secs,
                    p.cmd_preview
                );
            }
            if kill_all {
                let mut killed = 0usize;
                for p in &orphans {
                    if kill_pid(p.pid) {
                        killed += 1;
                    }
                }
                println!("Terminated {killed}/{} orphaned processes.", orphans.len());
            } else {
                println!("\nRun `gate ps --kill <PID>` or `gate ps --kill-all` to terminate.");
            }
        }

        Commands::CheckContext { file, level, out } => {
            let raw = fs::read_to_string(&file)
                .with_context(|| format!("failed reading {}", file.display()))?;
            let mut val: serde_json::Value =
                serde_json::from_str(&raw).context("input must be a valid JSON request")?;
            let model = val
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("claude-sonnet-4-5")
                .to_string();
            let ccfg = CleanConfig {
                level,
                ..cfg.clean.clone()
            };
            let rep = clean_request(&mut val, &ccfg);
            let price = lookup_price(&model);
            let pct = if rep.raw_chars == 0 {
                0.0
            } else {
                (rep.chars_saved as f64 / rep.raw_chars as f64) * 100.0
            };
            println!("Format             : {:?}", rep.format);
            println!(
                "Tool results       : {} modified / {} total",
                rep.tool_results_modified, rep.tool_results_seen
            );
            println!(
                "Context chars      : {} -> {} (-{} chars, -{:.1}%)",
                rep.raw_chars, rep.cleaned_chars, rep.chars_saved, pct
            );
            println!(
                "Est. tokens saved  : ~{} tokens (~${:.5} saved per turn on '{}')",
                rep.est_tokens_saved,
                price.saved_usd(rep.est_tokens_saved as u64),
                model
            );
            println!(
                "Breakdown          : lossless={} deduped={} squeezed={} stale_reads={} old_stubs={}",
                rep.lossless_saves,
                rep.deduped_results,
                rep.squeezed_results,
                rep.stale_reads_elided,
                rep.old_outputs_stubbed
            );
            if !rep.scan_warnings.is_empty() {
                println!("Anti-Scan Warnings :");
                for w in &rep.scan_warnings {
                    println!("  ! [{:?}] {}", w.kind, w.detail);
                }
            }
            if let Some(out_path) = out {
                fs::write(&out_path, serde_json::to_vec_pretty(&val)?)?;
                println!("Cleaned payload written to {}", out_path.display());
            }
        }

        Commands::Init { out, force } => {
            if out.exists() && !force {
                anyhow::bail!(
                    "{} already exists (pass `--force` to overwrite)",
                    out.display()
                );
            }
            fs::write(&out, GatewayConfig::sample_toml())?;
            println!("Wrote starter config to {}", out.display());
        }
    }

    Ok(())
}
