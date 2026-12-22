use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use gate::config::{GatewayConfig, ProviderConfig, ProviderKind, RouterConfig};
use gate::proxy::{GatewayState, build_router};
use gate::stats::{StatsSnapshot, StatsStore};
use gate_clean::CleanConfig;
use serde_json::{Value, json};

#[tokio::test]
async fn e2e_context_cleaning_failover_sse_translation_and_stats() {
    // 1. Mock Primary Upstream: always returns HTTP 429 to test automatic failover.
    let primary_app = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::TOO_MANY_REQUESTS, "rate limited") }),
    );
    let primary_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let primary_addr = primary_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(primary_listener, primary_app).await.unwrap();
    });

    // 2. Mock Fallback OpenAI-compatible Upstream: captures the translated & cleaned body
    //    and streams back OpenAI SSE chunks including reasoning, text, tool call, and cached token usage!
    let captured_body: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let cap_clone = captured_body.clone();
    let fallback_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                |State(cap): State<Arc<Mutex<Option<Value>>>>, Json(body): Json<Value>| async move {
                    *cap.lock().unwrap() = Some(body);
                    let sse_payload = concat!(
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"checking...\"}}]}\n\n",
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"All clean!\"}}]}\n\n",
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":200,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":150}}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse_payload))
                        .unwrap()
                        .into_response()
                },
            ),
        )
        .with_state(cap_clone);
    let fallback_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fallback_addr = fallback_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(fallback_listener, fallback_app).await.unwrap();
    });

    // 3. Spin up real AgentGate instance pointing primary -> 429 mock, fallback -> SSE mock.
    let tmp_state_dir = std::env::temp_dir().join(format!(
        "agentgate_e2e_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let stats = Arc::new(StatsStore::load_or_new(&tmp_state_dir));
    let cfg = GatewayConfig {
        listen: "127.0.0.1:0".to_string(),
        auto_clean_disk_on_start: false,
        disk_retention_days: 7,
        clean: CleanConfig::default(), // Aggressive L0+L1+L2
        router: RouterConfig {
            default: "flaky,gpt-4o".to_string(),
            fallbacks: vec!["deepseek,deepseek-chat".to_string()],
            ..RouterConfig::default()
        },
        providers: vec![
            ProviderConfig {
                name: "flaky".to_string(),
                kind: ProviderKind::OpenAi,
                base_url: format!("http://{primary_addr}/v1"),
                api_keys: vec!["sk-flaky".to_string()],
                models: vec!["gpt-4o".to_string()],
            },
            ProviderConfig {
                name: "deepseek".to_string(),
                kind: ProviderKind::OpenAi,
                base_url: format!("http://{fallback_addr}/v1"),
                api_keys: vec!["sk-ds-1".to_string(), "sk-ds-2".to_string()],
                models: vec!["deepseek-chat".to_string()],
            },
        ],
    };

    let gate_state = GatewayState::new(cfg, stats).unwrap();
    let gate_app = build_router(gate_state);
    let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gate_addr = gate_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(gate_listener, gate_app).await.unwrap();
    });

    // 4. Send an Anthropic `/v1/messages` streaming request stuffed with ANSI garbage,
    //    progress-bar frames, repeated log spam, and a reckless full-drive recursive scan command!
    let noisy_output = format!(
        "\x1b[32mDownloading 10%\rDownloading 50%\rDownloading 100%\x1b[0m\n{}",
        "info: compiling dependencyline\n".repeat(400)
    );
    let anth_req = json!({
        "model": "claude-sonnet-4-5",
        "system": "System instructions stay untouched.",
        "stream": true,
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "check project"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "Get-ChildItem -Recurse C:\\"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": noisy_output}
            ]}
        ]
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{gate_addr}/v1/messages"))
        .json(&anth_req)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-agentgate-provider")
            .unwrap()
            .to_str()
            .unwrap(),
        "deepseek"
    );
    let saved_hdr: u64 = resp
        .headers()
        .get("x-agentgate-saved-tokens")
        .unwrap()
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(saved_hdr > 2000, "expected >2000 saved tokens, got {saved_hdr}");

    let sse_text = resp.text().await.unwrap();
    assert!(sse_text.contains("event: message_start"));
    assert!(sse_text.contains("\"thinking_delta\""));
    assert!(sse_text.contains("All clean!"));
    assert!(sse_text.contains("event: message_stop"));

    // Verify upstream received OpenAI-translated payload WITH cleaned tool output (no ANSI, compressed repeats)!
    let upstream_received = captured_body.lock().unwrap().clone().unwrap();
    assert_eq!(upstream_received["model"], "deepseek-chat");
    assert_eq!(upstream_received["messages"][0]["role"], "system");
    assert_eq!(upstream_received["messages"][3]["role"], "tool");
    let tool_content = upstream_received["messages"][3]["content"].as_str().unwrap();
    assert!(!tool_content.contains("\x1b["));
    assert!(!tool_content.contains("Downloading 10%"));
    assert!(tool_content.contains("Downloading 100%"));
    assert!(tool_content.contains("[x400]"));

    // Verify `/gate/stats` recorded failover, token savings, 75% cache hit rate, and anti-scan alert!
    let snap: StatsSnapshot = client
        .get(format!("http://{gate_addr}/gate/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(snap.total_requests, 1);
    assert_eq!(snap.total_failovers, 1);
    assert!(snap.total_tokens_saved > 2000);
    assert_eq!(snap.total_cache_read_tokens, 150);
    assert_eq!(snap.total_input_tokens, 50);
    assert!((snap.cache_hit_pct() - 75.0).abs() < 0.1);
    assert_eq!(snap.scan_alerts.len(), 1);
    assert!(snap.scan_alerts[0].contains("wide recursive disk scan"));

    let _ = std::fs::remove_dir_all(&tmp_state_dir);
}
