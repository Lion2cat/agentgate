//! Live Ratatui terminal dashboard (`gate top`).

use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use gate_janitor::{JanitorConfig, apply_plan, scan_whitelist};
use ratatui::prelude::*;
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Table, Wrap};

use crate::stats::StatsSnapshot;

pub async fn run_top(gateway_addr: &str, state_dir: &Path, janitor_cfg: JanitorConfig) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = top_loop(&mut terminal, gateway_addr, state_dir, janitor_cfg).await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    res
}

async fn top_loop<B: Backend>(
    terminal: &mut Terminal<B>,
    gateway_addr: &str,
    state_dir: &Path,
    janitor_cfg: JanitorConfig,
) -> Result<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(350))
        .build()?;
    let stats_url = format!("http://{gateway_addr}/gate/stats");
    let reset_url = format!("http://{gateway_addr}/gate/reset");
    let selftest_url = format!("http://{gateway_addr}/gate/selftest");

    let mut snap = StatsSnapshot::default();
    let mut live_online = false;
    let mut status_banner =
        String::from("Keys: [q] quit  [t] test listener  [c] sweep disk caches  [r] reset stats");
    let mut last_fetch = Instant::now() - Duration::from_secs(5);

    loop {
        if last_fetch.elapsed() >= Duration::from_millis(600) {
            last_fetch = Instant::now();
            match client.get(&stats_url).send().await {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(s) = resp.json::<StatsSnapshot>().await {
                        snap = s;
                        live_online = true;
                    }
                }
                _ => {
                    live_online = false;
                    let file_path = state_dir.join("stats.json");
                    if let Ok(raw) = std::fs::read_to_string(&file_path)
                        && let Ok(s) = serde_json::from_str::<StatsSnapshot>(&raw)
                    {
                        snap = s;
                    }
                }
            }
        }

        terminal.draw(|f| draw_ui(f, gateway_addr, live_online, &snap, &status_banner))?;

        if event::poll(Duration::from_millis(150))?
            && let Event::Key(key) = event::read()?
            && key.kind == KeyEventKind::Press
        {
            match key.code {
                KeyCode::Char('q') | KeyCode::Esc => break,
                KeyCode::Char('c') => {
                    let plan = scan_whitelist(&janitor_cfg);
                    if plan.candidates.is_empty() {
                        status_banner = String::from("Whitelist sweep: already clean (0 bytes).");
                    } else if let Ok(rep) = apply_plan(&janitor_cfg, &plan) {
                        snap.disk_bytes_reclaimed += rep.bytes_reclaimed;
                        snap.disk_items_cleaned += rep.items_cleaned as u64;
                        status_banner = format!(
                            "Cleaned {} items ({}), undoable via `gate clean --undo`",
                            rep.items_cleaned,
                            fmt_bytes(rep.bytes_reclaimed)
                        );
                    }
                }
                KeyCode::Char('t') => match client.post(&selftest_url).send().await {
                    Ok(r) if r.status().is_success() => {
                        last_fetch = Instant::now() - Duration::from_secs(5);
                        status_banner = format!(
                            "Self-test passed: http://{gateway_addr} is actively listening & cleaning!"
                        );
                    }
                    _ => {
                        status_banner = format!(
                            "Listener at http://{gateway_addr} did not respond (check port conflict)."
                        );
                    }
                },
                KeyCode::Char('r') => {
                    let _ = client.post(&reset_url).send().await;
                    snap = StatsSnapshot::default();
                    status_banner = String::from("Telemetry counters reset.");
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn draw_ui(
    f: &mut Frame,
    gateway_addr: &str,
    live_online: bool,
    snap: &StatsSnapshot,
    banner: &str,
) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(5),
            Constraint::Length(9),
            Constraint::Min(8),
            Constraint::Length(2),
        ])
        .split(f.area());

    // Header
    let badge = if live_online {
        Span::styled(" LIVE ", Style::default().fg(Color::Black).bg(Color::Green).bold())
    } else {
        Span::styled(" OFFLINE LEDGER ", Style::default().fg(Color::Black).bg(Color::Yellow).bold())
    };
    let title = Line::from(vec![
        Span::styled(" AgentGate ", Style::default().fg(Color::Cyan).bold()),
        badge,
        Span::raw(format!("  endpoint: http://{gateway_addr}  (zero full-disk scan · aggressive L2 clean)")),
    ]);
    f.render_widget(
        Paragraph::new(title).block(Block::default().borders(Borders::ALL)),
        chunks[0],
    );

    // 4 KPI Cards
    let kpis = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(chunks[1]);

    let card1 = Paragraph::new(format!(
        "Requests: {}\nErrors: {} | Failovers: {}",
        snap.total_requests, snap.total_errors, snap.total_failovers
    ))
    .block(Block::default().title(" Traffic ").borders(Borders::ALL));

    let active_ctx = snap.latest_context_tokens();
    let ctx_hint = if active_ctx >= 150_000 {
        format!("Active Win: {}k (/compact!)", active_ctx / 1000)
    } else {
        format!("Active Win: {}k tok", active_ctx / 1000)
    };

    let card2 = Paragraph::new(format!(
        "Cleaned: {} tok ({:.1}%)\n{}",
        snap.total_tokens_saved,
        snap.context_reduction_pct(),
        ctx_hint
    ))
    .style(Style::default().fg(Color::Green))
    .block(Block::default().title(" Context Garbage ").borders(Borders::ALL));

    let card3 = Paragraph::new(format!(
        "Cache Hit: {:.1}%\nRead: {} | New: {}",
        snap.cache_hit_pct(),
        snap.total_cache_read_tokens,
        snap.total_input_tokens
    ))
    .style(Style::default().fg(Color::Cyan))
    .block(Block::default().title(" Prompt Cache ").borders(Borders::ALL));

    let card4 = Paragraph::new(format!(
        "Disk Freed: {} ({} files)\nScan Alerts: {}",
        fmt_bytes(snap.disk_bytes_reclaimed),
        snap.disk_items_cleaned,
        snap.scan_alerts.len()
    ))
    .style(Style::default().fg(Color::Yellow))
    .block(Block::default().title(" Disk & Anti-Scan ").borders(Borders::ALL));

    f.render_widget(card1, kpis[0]);
    f.render_widget(card2, kpis[1]);
    f.render_widget(card3, kpis[2]);
    f.render_widget(card4, kpis[3]);

    // Middle: Per-Model Table + Scan-Abuse Alerts
    let mid = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(chunks[2]);

    let model_rows: Vec<Row> = snap
        .by_model
        .iter()
        .map(|(name, m)| {
            Row::new(vec![
                Cell::from(name.clone()),
                Cell::from(m.requests.to_string()),
                Cell::from(format!("{}", m.cleaned_tokens_saved)),
                Cell::from(format!("{}", m.cache_read_tokens)),
                Cell::from(format!("{}", m.output_tokens)),
            ])
        })
        .collect();
    let model_table = Table::new(
        model_rows,
        [
            Constraint::Percentage(38),
            Constraint::Length(7),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(10),
        ],
    )
    .header(
        Row::new(["Source / Model", "Turns", "CleanedTok", "CacheTok", "OutTok"])
            .style(Style::default().fg(Color::Cyan).bold()),
    )
    .block(Block::default().title(" Active Models ").borders(Borders::ALL));
    f.render_widget(model_table, mid[0]);

    let alert_text = if snap.scan_alerts.is_empty() {
        String::from("No excessive disk-scanning tool calls detected.")
    } else {
        snap.scan_alerts
            .iter()
            .take(6)
            .map(|a| format!("• {a}"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let alerts_widget = Paragraph::new(alert_text)
        .style(if snap.scan_alerts.is_empty() {
            Style::default().fg(Color::DarkGray)
        } else {
            Style::default().fg(Color::LightRed)
        })
        .wrap(Wrap { trim: true })
        .block(Block::default().title(" Anti-Scan Guard Alerts ").borders(Borders::ALL));
    f.render_widget(alerts_widget, mid[1]);

    // Bottom: Recent Request Stream
    let req_rows: Vec<Row> = snap
        .recent
        .iter()
        .take(20)
        .map(|ev| {
            let status_style = if ev.status < 400 {
                Style::default().fg(Color::Green)
            } else {
                Style::default().fg(Color::Red)
            };
            Row::new(vec![
                Cell::from(ev.inbound_format.clone()),
                Cell::from(format!("{}/{}", ev.routed_provider, ev.routed_model)),
                Cell::from(ev.status.to_string()).style(status_style),
                Cell::from(format!("{}ms", ev.latency_ms)),
                Cell::from(format!("-{} tok", ev.est_tokens_saved)),
                Cell::from(format!("{}/{}", ev.input_tokens, ev.cache_read_tokens)),
                Cell::from(format!("{}", ev.output_tokens)),
            ])
        })
        .collect();
    let recent_table = Table::new(
        req_rows,
        [
            Constraint::Length(10),
            Constraint::Percentage(34),
            Constraint::Length(7),
            Constraint::Length(9),
            Constraint::Length(12),
            Constraint::Length(16),
            Constraint::Length(9),
        ],
    )
    .header(
        Row::new([
            "Source",
            "Model",
            "Status",
            "Latency",
            "Cleaned",
            "New/CachedIn",
            "OutTok",
        ])
        .style(Style::default().fg(Color::Cyan).bold()),
    )
    .block(Block::default().title(" Recent Requests ").borders(Borders::ALL));
    f.render_widget(recent_table, chunks[3]);

    // Footer
    f.render_widget(
        Paragraph::new(format!(" {banner}")).style(Style::default().fg(Color::Gray)),
        chunks[4],
    );
}

pub fn fmt_bytes(b: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let bf = b as f64;
    if bf >= GB {
        format!("{:.2} GB", bf / GB)
    } else if bf >= MB {
        format!("{:.2} MB", bf / MB)
    } else if bf >= KB {
        format!("{:.1} KB", bf / KB)
    } else {
        format!("{b} B")
    }
}
