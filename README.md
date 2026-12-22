# AgentGate (`gate`)

**High-performance multi-model local gateway + aggressive context & disk garbage cleaner for AI coding agents — with zero full-disk scanning.**

Built in Rust as a single cross-platform binary (`gate`), focused purely on **eliminating AI agent process bloat** (context garbage, disk cache/session bloat, and orphaned background processes) while routing across any model without scanning your hard drive.

---

## Core Capabilities

1. **Multi-Model Gateway & Protocol Translator (`gate serve`)**
   - Translates **Anthropic `/v1/messages` <-> OpenAI `/v1/chat/completions`** in both directions (including **streaming SSE**, tool calls, extended thinking / `reasoning_content`, images, and prompt-cache usage metrics).
   - Connect Claude Code, Codex CLI, OpenCode, Gemini CLI, Cursor, or custom scripts to **Claude, GPT, Gemini, DeepSeek, OpenRouter, or local Ollama** without MITM certificates.
   - Scenario routing (`default`, `background`, `think`, `long_context`), multi-key round-robin rotation, and automatic failover on `429` / `5xx`.
   - Natively imports existing `~/.claude-code-router/config.json` or `agentgate.toml`.

2. **Aggressive, Prompt-Cache-Friendly Context Cleaner (`gate-clean`)**
   - **L0 (Lossless)**: Strips ANSI/OSC terminal escapes, collapses `\r` progress-bar/spinner frames, folds consecutive identical log lines (`[xN]`), trims blank runs.
   - **L1 (Normal)**: Deduplicates identical tool outputs across turns; squeezes huge build/test logs into `head + error/warn lines + frequency-ranked Drain-style templates + tail`.
   - **L2 (Aggressive — default)**: Elides stale file reads superseded by later reads/edits of the same file; stubs old bulky tool outputs outside the protected recent window.
   - **Guardrails**:
     - System prompts, tool schemas, and signed `thinking` blocks are **never mutated**.
     - Non-zero exit / error tool outputs are **never lossy-compressed**.
     - **Epoch-quantized horizon**: prefix bytes stay 100% byte-identical across turns within each epoch so provider prompt caches keep hitting.
     - Instant fallback: set `GATE_CLEAN=safe` (or header `x-gate-clean: safe`) anytime.

3. **Zero-Scan Whitelist Disk & Process Janitor (`gate clean`, `gate ps`)**
   - **Never walks your hard drive** — checks file metadata *only* inside known agent cache/session folders (`~/.claude`, `~/.codex`, `~/.gemini`, `~/.opencode`) and optional `--project` via `git status` / `git worktree list`.
   - Protects `memory/`, `settings.json`, `CLAUDE.md`, credentials, and Codex SQLite databases (surfaces safe `codex delete <id>` advisories instead of raw-deleting indexed files).
   - Salvages token usage metrics from old `.jsonl` transcripts before cleaning, moves items to an undoable vault (`gate clean --undo`) or OS Recycle Bin (`--system-trash`), and caps its own vault size.

4. **Anti-Scan Guard & Live Hygiene Dashboard (`gate`, `gate top`, `gate stats`)**
   - Passively tails active OAuth agent transcripts (`agy` CLI / Antigravity Desktop App, etc.) with byte-offset cursors (zero disk scan) alongside proxied agents (`gate run <agent>`).
   - Flags excessive recursive disk scans (`find /`, `Get-ChildItem -Recurse C:\`, `node_modules` crawls) and advises when active context windows grow bloated (`/compact`).

---

## Installation (macOS / Linux / Windows)

### Prebuilt Binaries (GitHub Releases)

Download the prebuilt binary for your platform from [Releases](https://github.com/Lion2cat/agentgate/releases):

```bash
# macOS (Apple Silicon M1/M2/M3/M4)
curl -fsSL https://github.com/Lion2cat/agentgate/releases/latest/download/gate-macos-arm64.tar.gz | tar -xz
sudo mv gate /usr/local/bin/

# macOS (Intel)
curl -fsSL https://github.com/Lion2cat/agentgate/releases/latest/download/gate-macos-x86_64.tar.gz | tar -xz
sudo mv gate /usr/local/bin/

# Linux (x86_64)
curl -fsSL https://github.com/Lion2cat/agentgate/releases/latest/download/gate-linux-x86_64.tar.gz | tar -xz
sudo mv gate /usr/local/bin/
```

### Build from Source

```bash
cargo install --git https://github.com/Lion2cat/agentgate.git gate
```

---

## Quick Start

```powershell
# 1. Generate a starter config (or let AgentGate auto-import ~/.claude-code-router/config.json)
gate init

# 2. Start the gateway (runs a fast whitelist disk cache sweep on startup by default)
gate serve

# 3. Point any agent at AgentGate (no certs required):
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:3456"
$env:OPENAI_BASE_URL    = "http://127.0.0.1:3456/v1"

# 4. Watch live token savings, prompt cache hit rate, cost, and anti-scan alerts
gate top
```

## Everyday Commands

```powershell
gate clean                  # Preview reclaimable agent disk garbage (dry-run, zero disk crawl)
gate clean --apply          # Clean into reversible vault (default retention: 7 days)
gate clean --undo           # Restore the last cleaned batch byte-for-byte
gate clean --project .      # Also check current repo via `git status` / `git worktree`
gate ps                     # Detect orphaned MCP servers & lingering agent subprocesses
gate stats                  # Show cumulative tokens saved, cache hit %, and USD saved
gate check-context req.json # Offline dry-run of context cleaning on any request JSON
```

---

## License

Licensed under the **MIT + NO CLAUDE License ([MITNC-1.0](./LICENSE))** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).
Copyright (c) 2026 Lion2cat.

