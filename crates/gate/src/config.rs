use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use gate_clean::CleanConfig;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Anthropic,
    OpenAi,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    #[serde(default)]
    pub api_keys: Vec<String>,
    #[serde(default)]
    pub models: Vec<String>,
}

impl ProviderConfig {
    /// Resolve `"$ENV_VAR"` entries into actual environment variable values,
    /// filtering out unset / empty keys.
    pub fn resolved_keys(&self) -> Vec<String> {
        let mut out = Vec::new();
        for raw in &self.api_keys {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(var_name) = trimmed.strip_prefix('$') {
                if let Ok(val) = std::env::var(var_name)
                    && !val.trim().is_empty()
                {
                    out.push(val.trim().to_string());
                }
            } else {
                out.push(trimmed.to_string());
            }
        }
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RouterConfig {
    /// Primary `"provider,model"` route when no specialized rule matches.
    /// If empty, uses the inbound model name on the matching protocol provider.
    pub default: String,
    /// Fast/cheap route for background/subagent/haiku/flash requests.
    pub background: Option<String>,
    /// Route when reasoning / extended thinking is requested.
    pub think: Option<String>,
    /// Route when estimated prompt tokens exceed `long_context_threshold_tokens`.
    pub long_context: Option<String>,
    pub long_context_threshold_tokens: usize,
    /// Ordered failover `"provider,model"` list tried when primary fails (429 / 5xx / network).
    pub fallbacks: Vec<String>,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            default: String::new(),
            background: None,
            think: None,
            long_context: None,
            long_context_threshold_tokens: 60_000,
            fallbacks: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    pub listen: String,
    pub auto_clean_disk_on_start: bool,
    pub disk_retention_days: u64,
    pub clean: CleanConfig,
    pub router: RouterConfig,
    pub providers: Vec<ProviderConfig>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:3456".to_string(),
            auto_clean_disk_on_start: true,
            disk_retention_days: 7,
            clean: CleanConfig::default(),
            router: RouterConfig::default(),
            providers: default_providers(),
        }
    }
}

pub fn default_providers() -> Vec<ProviderConfig> {
    vec![
        ProviderConfig {
            name: "anthropic".to_string(),
            kind: ProviderKind::Anthropic,
            base_url: "https://api.anthropic.com".to_string(),
            api_keys: vec!["$ANTHROPIC_API_KEY".to_string()],
            models: vec![
                "claude-sonnet-4-5".to_string(),
                "claude-opus-4-5".to_string(),
                "claude-3-5-haiku-latest".to_string(),
            ],
        },
        ProviderConfig {
            name: "openai".to_string(),
            kind: ProviderKind::OpenAi,
            base_url: "https://api.openai.com/v1".to_string(),
            api_keys: vec!["$OPENAI_API_KEY".to_string()],
            models: vec!["gpt-4o".to_string(), "gpt-4o-mini".to_string(), "o3-mini".to_string()],
        },
        ProviderConfig {
            name: "gemini".to_string(),
            kind: ProviderKind::OpenAi,
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
            api_keys: vec!["$GEMINI_API_KEY".to_string()],
            models: vec!["gemini-2.5-pro".to_string(), "gemini-2.5-flash".to_string()],
        },
        ProviderConfig {
            name: "deepseek".to_string(),
            kind: ProviderKind::OpenAi,
            base_url: "https://api.deepseek.com/v1".to_string(),
            api_keys: vec!["$DEEPSEEK_API_KEY".to_string()],
            models: vec!["deepseek-chat".to_string(), "deepseek-reasoner".to_string()],
        },
        ProviderConfig {
            name: "openrouter".to_string(),
            kind: ProviderKind::OpenAi,
            base_url: "https://openrouter.ai/api/v1".to_string(),
            api_keys: vec!["$OPENROUTER_API_KEY".to_string()],
            models: vec![],
        },
        ProviderConfig {
            name: "ollama".to_string(),
            kind: ProviderKind::OpenAi,
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            api_keys: vec!["ollama".to_string()],
            models: vec!["qwen2.5-coder:14b".to_string()],
        },
    ]
}

impl GatewayConfig {
    /// Load TOML config, or import `~/.claude-code-router/config.json` automatically,
    /// or fall back to built-in zero-config defaults.
    pub fn load(explicit: Option<&Path>, home_dir: &Path) -> Result<(Self, Option<PathBuf>)> {
        if let Some(p) = explicit {
            let raw = fs::read_to_string(p)
                .with_context(|| format!("failed reading config {}", p.display()))?;
            let cfg = if p.extension().and_then(|e| e.to_str()) == Some("json") {
                Self::from_ccr_json(&raw)?
            } else {
                toml::from_str(&raw)
                    .with_context(|| format!("failed parsing TOML {}", p.display()))?
            };
            return Ok((cfg, Some(p.to_path_buf())));
        }

        let candidates = [
            PathBuf::from("agentgate.toml"),
            home_dir.join(".agentgate").join("config.toml"),
        ];
        for c in candidates {
            if c.is_file() {
                let raw = fs::read_to_string(&c)?;
                let cfg: Self = toml::from_str(&raw)
                    .with_context(|| format!("failed parsing {}", c.display()))?;
                return Ok((cfg, Some(c)));
            }
        }

        let ccr = home_dir.join(".claude-code-router").join("config.json");
        if ccr.is_file()
            && let Ok(raw) = fs::read_to_string(&ccr)
            && let Ok(cfg) = Self::from_ccr_json(&raw)
        {
            return Ok((cfg, Some(ccr)));
        }

        Ok((Self::default(), None))
    }

    /// Import `claude-code-router` (`~/.claude-code-router/config.json`) format seamlessly.
    pub fn from_ccr_json(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw).context("invalid claude-code-router JSON")?;
        let mut cfg = Self::default();

        if let Some(port) = v.get("PORT").and_then(|p| p.as_u64()) {
            let host = v
                .get("HOST")
                .and_then(|h| h.as_str())
                .unwrap_or("127.0.0.1");
            cfg.listen = format!("{host}:{port}");
        }

        if let Some(arr) = v
            .get("Providers")
            .or_else(|| v.get("providers"))
            .and_then(|p| p.as_array())
        {
            let mut providers = Vec::new();
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("custom")
                    .to_string();
                let raw_url = item
                    .get("api_base_url")
                    .or_else(|| item.get("base_url"))
                    .and_then(|u| u.as_str())
                    .unwrap_or("https://api.openai.com/v1");
                // CCR often specifies full `/chat/completions` URL; normalize to base URL.
                let base_url = raw_url
                    .trim_end_matches('/')
                    .trim_end_matches("/chat/completions")
                    .trim_end_matches("/v1/messages")
                    .to_string();
                let kind = if base_url.contains("anthropic.com") {
                    ProviderKind::Anthropic
                } else {
                    ProviderKind::OpenAi
                };
                let mut api_keys = Vec::new();
                if let Some(k) = item.get("api_key").and_then(|k| k.as_str())
                    && !k.is_empty()
                {
                    api_keys.push(k.to_string());
                }
                if let Some(ks) = item.get("api_keys").and_then(|k| k.as_array()) {
                    for k in ks.iter().filter_map(|x| x.as_str()) {
                        if !k.is_empty() {
                            api_keys.push(k.to_string());
                        }
                    }
                }
                let models = item
                    .get("models")
                    .and_then(|m| m.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                providers.push(ProviderConfig {
                    name,
                    kind,
                    base_url,
                    api_keys,
                    models,
                });
            }
            if !providers.is_empty() {
                cfg.providers = providers;
            }
        }

        if let Some(r) = v.get("Router").or_else(|| v.get("router")) {
            if let Some(d) = r.get("default").and_then(|x| x.as_str()) {
                cfg.router.default = d.to_string();
            }
            cfg.router.background = r
                .get("background")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            cfg.router.think = r.get("think").and_then(|x| x.as_str()).map(str::to_string);
            cfg.router.long_context = r
                .get("longContext")
                .or_else(|| r.get("long_context"))
                .and_then(|x| x.as_str())
                .map(str::to_string);
            if let Some(th) = r
                .get("longContextThreshold")
                .or_else(|| r.get("long_context_threshold_tokens"))
                .and_then(|x| x.as_u64())
            {
                cfg.router.long_context_threshold_tokens = th as usize;
            }
        }

        Ok(cfg)
    }

    pub fn sample_toml() -> String {
        toml::to_string_pretty(&Self::default()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_claude_code_router_json() {
        let ccr = r#"{
            "PORT": 3456,
            "Providers": [
                {
                    "name": "deepseek",
                    "api_base_url": "https://api.deepseek.com/v1/chat/completions",
                    "api_key": "sk-test",
                    "models": ["deepseek-chat", "deepseek-reasoner"]
                }
            ],
            "Router": {
                "default": "deepseek,deepseek-chat",
                "think": "deepseek,deepseek-reasoner",
                "longContextThreshold": 80000
            }
        }"#;
        let cfg = GatewayConfig::from_ccr_json(ccr).unwrap();
        assert_eq!(cfg.providers.len(), 1);
        assert_eq!(cfg.providers[0].base_url, "https://api.deepseek.com/v1");
        assert_eq!(cfg.router.default, "deepseek,deepseek-chat");
        assert_eq!(cfg.router.think.as_deref(), Some("deepseek,deepseek-reasoner"));
        assert_eq!(cfg.router.long_context_threshold_tokens, 80_000);
    }
}
