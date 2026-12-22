//! Whitelist-only disk & orphaned-process janitor for AI coding agents.
//!
//! Core guarantees:
//! 1. **Zero full-disk scan**: only touches known agent data subfolders and
//!    `git status` / `git worktree` metadata when `--project` is passed.
//! 2. **Sacred files untouched**: credentials, memories, settings, and SQLite
//!    state indexes (like Codex's) are never deleted.
//! 3. **Reversible**: moves items to a manifest-backed vault (`--undo`) or OS
//!    Recycle Bin (`--system-trash`), salvaging token usage stats first.

pub mod disk;
pub mod proc_clean;

pub use disk::{
    Advisory, ApplyReport, Candidate, Category, JanitorConfig, ScanPlan, UndoReport, UsageHarvest,
    apply_plan, default_home_dir, default_state_dir, scan_whitelist, undo_last,
};
pub use proc_clean::{OrphanKind, OrphanProcess, find_orphan_processes, kill_pid};
