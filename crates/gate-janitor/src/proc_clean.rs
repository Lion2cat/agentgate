//! Orphaned MCP server & agent child process inspector (zero disk scan).

use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, RefreshKind, System};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrphanKind {
    McpServer,
    AgentSubshell,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrphanProcess {
    pub pid: u32,
    pub parent_pid: Option<u32>,
    pub name: String,
    pub kind: OrphanKind,
    pub memory_bytes: u64,
    pub run_time_secs: u64,
    pub cmd_preview: String,
}

/// Inspect live OS process table (never touches disk) for orphaned MCP servers
/// or lingering agent child processes whose parent agent exited.
pub fn find_orphan_processes() -> Vec<OrphanProcess> {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::everything()),
    );
    sys.refresh_processes(ProcessesToUpdate::All, true);

    let self_pid = std::process::id();
    let procs = sys.processes();
    let mut out = Vec::new();

    for (&pid, proc_info) in procs {
        let pid_u32 = pid.as_u32();
        if pid_u32 == self_pid {
            continue;
        }
        let name = proc_info.name().to_string_lossy().to_string();
        let cmd_joined = proc_info
            .cmd()
            .iter()
            .map(|s| s.to_string_lossy())
            .collect::<Vec<_>>()
            .join(" ");
        let hay = format!("{} {}", name, cmd_joined).to_ascii_lowercase();

        let kind = if looks_like_mcp(&hay) {
            Some(OrphanKind::McpServer)
        } else if looks_like_agent_subshell(&hay) {
            Some(OrphanKind::AgentSubshell)
        } else {
            None
        };
        let Some(kind) = kind else {
            continue;
        };

        // Check whether parent still exists and is an active host (not dead / reparented to PID 1 / explorer).
        let parent_pid = proc_info.parent().map(|p| p.as_u32());
        let parent_missing_or_reparented = match proc_info.parent() {
            None => true,
            Some(ppid) => {
                if ppid.as_u32() <= 1 {
                    true
                } else {
                    match procs.get(&ppid) {
                        None => true,
                        Some(parent) => {
                            let pname = parent.name().to_string_lossy().to_ascii_lowercase();
                            matches!(
                                pname.as_str(),
                                "init" | "systemd" | "launchd" | "services.exe" | "wininit.exe"
                            )
                        }
                    }
                }
            }
        };

        if parent_missing_or_reparented {
            let preview = if cmd_joined.is_empty() {
                name.clone()
            } else if cmd_joined.len() > 120 {
                let mut end = 120;
                while !cmd_joined.is_char_boundary(end) {
                    end -= 1;
                }
                format!("{}...", &cmd_joined[..end])
            } else {
                cmd_joined
            };
            out.push(OrphanProcess {
                pid: pid_u32,
                parent_pid,
                name,
                kind,
                memory_bytes: proc_info.memory(),
                run_time_secs: proc_info.run_time(),
                cmd_preview: preview,
            });
        }
    }

    out.sort_by(|a, b| b.memory_bytes.cmp(&a.memory_bytes));
    out
}

pub fn kill_pid(pid: u32) -> bool {
    let mut sys = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing()),
    );
    sys.refresh_processes(ProcessesToUpdate::Some(&[Pid::from_u32(pid)]), true);
    if let Some(p) = sys.process(Pid::from_u32(pid)) {
        p.kill()
    } else {
        false
    }
}

pub fn looks_like_mcp(lower_cmd: &str) -> bool {
    lower_cmd.contains("@modelcontextprotocol/")
        || lower_cmd.contains("mcp-server")
        || lower_cmd.contains("fastmcp")
        || lower_cmd.contains("tui-mcp")
        || lower_cmd.contains("terminal-mcp")
        || (lower_cmd.contains("mcp") && (lower_cmd.contains("npx ") || lower_cmd.contains("uvx ")))
}

fn looks_like_agent_subshell(lower_cmd: &str) -> bool {
    lower_cmd.contains("tmpclaude-") || lower_cmd.contains(".claude/shell-snapshots")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_signature_detection() {
        assert!(looks_like_mcp("node npx @modelcontextprotocol/server-filesystem /tmp"));
        assert!(looks_like_mcp("uvx mcp-server-git --repository ."));
        assert!(!looks_like_mcp("cargo test --workspace"));
    }
}
