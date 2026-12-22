//! High-performance Axum multi-model gateway with inline context garbage cleaning,
//! smart scenario routing, round-robin key rotation, automatic failover, and zero-copy SSE streaming.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use gate_clean::{CleanConfig, CleanReport, Level, clean_request};
use serde_json::{Value, json};

use crate::config::{GatewayConfig, ProviderConfig, ProviderKind};
use crate::pricing::lookup_price;
use crate::stats::{RequestEvent, StatsStore, now_unix};
use crate::translate::{
    AnthropicToOpenAiSse, OpenAiToAnthropicSse, PassiveSseUsageObserver, UsageCounts,
    anthropic_to_openai_req, anthropic_to_openai_resp, extract_usage_from_anthropic,
    extract_usage_from_openai, openai_to_anthropic_req, openai_to_anthropic_resp,
    sanitize_for_anthropic,
};

pub struct GatewayState {
    pub cfg: GatewayConfig,
    pub client: reqwest::Client,
    pub stats: Arc<StatsStore>,
    key_cursors: Vec<AtomicUsize>,
}

impl GatewayState {
    pub fn new(cfg: GatewayConfig, stats: Arc<StatsStore>) -> Result<Arc<Self>> {
        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(16)
            .tcp_nodelay(true)
            .build()?;
        let key_cursors = (0..cfg.providers.len())
            .map(|_| AtomicUsize::new(0))
            .collect();
        Ok(Arc::new(Self {
            cfg,
            client,
            stats,
            key_cursors,
        }))
    }

    fn next_api_key(&self, provider_idx: usize, caller_key: Option<&str>) -> Option<String> {
        let keys = self.cfg.providers[provider_idx].resolved_keys();
        if keys.is_empty() {
            return caller_key.map(str::to_string);
        }
        let cursor = self.key_cursors[provider_idx].fetch_add(1, Ordering::Relaxed);
        Some(keys[cursor % keys.len()].clone())
    }
}

pub fn build_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/messages", post(handle_anthropic_messages))
        .route("/v1/messages/count_tokens", post(handle_count_tokens))
        .route("/v1/chat/completions", post(handle_openai_completions))
        .route("/chat/completions", post(handle_openai_completions))
        .route("/v1/models", get(handle_list_models))
        .route("/health", get(handle_health))
        .route("/gate/stats", get(handle_stats))
        .route("/gate/reset", post(handle_reset))
        .route("/gate/selftest", post(handle_selftest))
        .with_state(state)
}

async fn handle_health(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "agentgate",
        "clean_level": state.cfg.clean.level,
        "providers": state.cfg.providers.iter().map(|p| &p.name).collect::<Vec<_>>()
    }))
}

async fn handle_stats(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    Json(serde_json::to_value(state.stats.snapshot()).unwrap_or_else(|_| json!({})))
}

async fn handle_reset(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    state.stats.reset();
    Json(json!({"reset": true}))
}

async fn handle_selftest(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    let started = Instant::now();
    let noisy = format!(
        "\x1b[32mDownloading 10%\rDownloading 60%\rDownloading 100%\x1b[0m\n{}",
        "info: compiling crate_dep v0.1.0\n".repeat(250)
    );
    let mut sample = json!({
        "model": "selftest",
        "system": "selftest",
        "messages": [
            {"role": "user", "content": "verify listener"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "st1", "name": "bash", "input": {"command": "cargo build"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "st1", "content": noisy}
            ]}
        ]
    });
    let rep = clean_request(&mut sample, &state.cfg.clean);
    record_telemetry(
        &state.stats,
        ProviderKind::Anthropic,
        "selftest",
        "local",
        "selftest-probe",
        200,
        started.elapsed().as_millis() as u64,
        &rep,
        UsageCounts {
            input_tokens: 120,
            output_tokens: 32,
            cache_read_tokens: 380,
            cache_creation_tokens: 0,
        },
        0,
    );
    Json(json!({
        "ok": true,
        "chars_saved": rep.chars_saved,
        "est_tokens_saved": rep.est_tokens_saved
    }))
}

async fn handle_list_models(State(state): State<Arc<GatewayState>>) -> Json<Value> {
    let mut data = Vec::new();
    for p in &state.cfg.providers {
        for m in &p.models {
            data.push(json!({
                "id": format!("{},{}", p.name, m),
                "object": "model",
                "owned_by": p.name
            }));
        }
    }
    Json(json!({"object": "list", "data": data}))
}

async fn handle_count_tokens(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Ok(mut payload) = serde_json::from_slice::<Value>(&body) else {
        return json_error(StatusCode::BAD_REQUEST, "invalid JSON payload");
    };
    let clean_cfg = effective_clean_config(&state.cfg.clean, &headers);
    let _ = clean_request(&mut payload, &clean_cfg);
    let serialized = serde_json::to_string(&payload).unwrap_or_default();
    let est_tokens = (serialized.len() / 4).max(1);
    Json(json!({"input_tokens": est_tokens})).into_response()
}

async fn handle_anthropic_messages(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    dispatch_request(state, ProviderKind::Anthropic, headers, body).await
}

async fn handle_openai_completions(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    dispatch_request(state, ProviderKind::OpenAi, headers, body).await
}

async fn dispatch_request(
    state: Arc<GatewayState>,
    inbound_kind: ProviderKind,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let started = Instant::now();
    let Ok(mut payload) = serde_json::from_slice::<Value>(&body) else {
        return json_error(StatusCode::BAD_REQUEST, "invalid JSON request body");
    };

    let requested_model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("default")
        .to_string();
    let is_stream = payload
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);

    // Step 1: Inline context garbage cleaning (L0 + L1 + L2 aggressive by default).
    let clean_cfg = effective_clean_config(&state.cfg.clean, &headers);
    let clean_rep = clean_request(&mut payload, &clean_cfg);

    // Step 2: Build ordered candidate route list (primary route + configured fallbacks).
    let approx_tokens = body.len() / 4;
    let candidates = resolve_route_chain(&state.cfg, inbound_kind, &payload, &requested_model, approx_tokens);
    if candidates.is_empty() {
        return json_error(
            StatusCode::BAD_GATEWAY,
            "no upstream providers configured in AgentGate",
        );
    }

    let caller_key = extract_caller_key(&headers);
    let anthropic_beta = headers
        .get("anthropic-beta")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);

    let mut last_err_status = StatusCode::BAD_GATEWAY;
    let mut last_err_body = String::from("all upstream attempts failed");
    let mut failovers = 0u64;

    for (attempt_idx, (prov_idx, target_model)) in candidates.iter().enumerate() {
        if attempt_idx > 0 {
            failovers += 1;
        }
        let provider = &state.cfg.providers[*prov_idx];
        let api_key = state.next_api_key(*prov_idx, caller_key.as_deref());

        let outbound_json = prepare_outbound_body(inbound_kind, provider.kind, &payload, target_model);
        let url = build_upstream_url(provider);

        let mut req_builder = state
            .client
            .post(&url)
            .header(header::CONTENT_TYPE, "application/json");

        match provider.kind {
            ProviderKind::Anthropic => {
                if let Some(k) = &api_key {
                    req_builder = req_builder.header("x-api-key", k);
                }
                req_builder = req_builder.header("anthropic-version", "2023-06-01");
                if let Some(beta) = &anthropic_beta
                    && inbound_kind == ProviderKind::Anthropic
                {
                    req_builder = req_builder.header("anthropic-beta", beta);
                }
            }
            ProviderKind::OpenAi => {
                if let Some(k) = &api_key {
                    req_builder = req_builder.header(header::AUTHORIZATION, format!("Bearer {k}"));
                }
            }
        }

        let send_res = req_builder.json(&outbound_json).send().await;
        let upstream_resp = match send_res {
            Ok(r) => r,
            Err(e) => {
                last_err_status = StatusCode::BAD_GATEWAY;
                last_err_body = format!("upstream '{}' connection error: {e}", provider.name);
                continue;
            }
        };

        let status_code = upstream_resp.status();
        // Retry next fallback on rate-limit (429) or upstream 5xx server errors!
        if (status_code.as_u16() == 429 || status_code.is_server_error())
            && attempt_idx + 1 < candidates.len()
        {
            last_err_status = StatusCode::from_u16(status_code.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            last_err_body = upstream_resp.text().await.unwrap_or_default();
            continue;
        }

        return finalize_response(
            state.clone(),
            inbound_kind,
            provider.clone(),
            requested_model,
            target_model.clone(),
            is_stream,
            upstream_resp,
            clean_rep,
            failovers,
            started,
        )
        .await;
    }

    record_telemetry(
        &state.stats,
        inbound_kind,
        &requested_model,
        "none",
        &requested_model,
        last_err_status.as_u16(),
        started.elapsed().as_millis() as u64,
        &clean_rep,
        UsageCounts::default(),
        failovers,
    );
    json_error(last_err_status, &last_err_body)
}

#[allow(clippy::too_many_arguments)]
async fn finalize_response(
    state: Arc<GatewayState>,
    inbound_kind: ProviderKind,
    provider: ProviderConfig,
    requested_model: String,
    target_model: String,
    is_stream: bool,
    upstream_resp: reqwest::Response,
    clean_rep: CleanReport,
    failovers: u64,
    started: Instant,
) -> Response {
    let status = StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::OK);

    if !status.is_success() {
        let err_bytes = upstream_resp.bytes().await.unwrap_or_default();
        record_telemetry(
            &state.stats,
            inbound_kind,
            &requested_model,
            &provider.name,
            &target_model,
            status.as_u16(),
            started.elapsed().as_millis() as u64,
            &clean_rep,
            UsageCounts::default(),
            failovers,
        );
        return Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-agentgate-saved-tokens", clean_rep.est_tokens_saved.to_string())
            .body(Body::from(err_bytes))
            .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
    }

    if !is_stream {
        let raw_bytes = match upstream_resp.bytes().await {
            Ok(b) => b,
            Err(e) => return json_error(StatusCode::BAD_GATEWAY, &format!("read upstream body: {e}")),
        };
        let upstream_json: Value = serde_json::from_slice(&raw_bytes).unwrap_or_else(|_| json!({}));

        let (out_bytes, usage) = match (inbound_kind, provider.kind) {
            (ProviderKind::Anthropic, ProviderKind::Anthropic) => {
                let u = extract_usage_from_anthropic(&upstream_json);
                (raw_bytes, u)
            }
            (ProviderKind::OpenAi, ProviderKind::OpenAi) => {
                let u = extract_usage_from_openai(&upstream_json);
                (raw_bytes, u)
            }
            (ProviderKind::Anthropic, ProviderKind::OpenAi) => {
                let (anth, u) = openai_to_anthropic_resp(&upstream_json, &target_model);
                (Bytes::from(serde_json::to_vec(&anth).unwrap_or_default()), u)
            }
            (ProviderKind::OpenAi, ProviderKind::Anthropic) => {
                let (oai, u) = anthropic_to_openai_resp(&upstream_json, &target_model);
                (Bytes::from(serde_json::to_vec(&oai).unwrap_or_default()), u)
            }
        };

        record_telemetry(
            &state.stats,
            inbound_kind,
            &requested_model,
            &provider.name,
            &target_model,
            status.as_u16(),
            started.elapsed().as_millis() as u64,
            &clean_rep,
            usage,
            failovers,
        );

        return Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-agentgate-provider", &provider.name)
            .header("x-agentgate-model", &target_model)
            .header("x-agentgate-saved-tokens", clean_rep.est_tokens_saved.to_string())
            .body(Body::from(out_bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    // Streaming SSE path: zero-buffering chunk pipeline with usage recording on stream completion!
    let saved_hdr = clean_rep.est_tokens_saved.to_string();
    let prov_hdr = provider.name.clone();
    let model_hdr = target_model.clone();
    let stats = state.stats.clone();
    let byte_stream = upstream_resp.bytes_stream();

    let out_body = match (inbound_kind, provider.kind) {
        (a, b) if a == b => {
            // Same protocol: zero-copy byte pass-through + passive usage observer!
            let s = async_stream_passthrough(byte_stream, move |obs_usage| {
                record_telemetry(
                    &stats,
                    inbound_kind,
                    &requested_model,
                    &provider.name,
                    &target_model,
                    status.as_u16(),
                    started.elapsed().as_millis() as u64,
                    &clean_rep,
                    obs_usage,
                    failovers,
                );
            });
            Body::from_stream(s)
        }
        (ProviderKind::Anthropic, ProviderKind::OpenAi) => {
            let s = async_stream_oai_to_anth(
                byte_stream,
                target_model.clone(),
                move |usage| {
                    record_telemetry(
                        &stats,
                        inbound_kind,
                        &requested_model,
                        &provider.name,
                        &target_model,
                        status.as_u16(),
                        started.elapsed().as_millis() as u64,
                        &clean_rep,
                        usage,
                        failovers,
                    );
                },
            );
            Body::from_stream(s)
        }
        (ProviderKind::OpenAi, ProviderKind::Anthropic) => {
            let s = async_stream_anth_to_oai(
                byte_stream,
                target_model.clone(),
                move |usage| {
                    record_telemetry(
                        &stats,
                        inbound_kind,
                        &requested_model,
                        &provider.name,
                        &target_model,
                        status.as_u16(),
                        started.elapsed().as_millis() as u64,
                        &clean_rep,
                        usage,
                        failovers,
                    );
                },
            );
            Body::from_stream(s)
        }
        _ => unreachable!(),
    };

    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-agentgate-provider", prov_hdr)
        .header("x-agentgate-model", model_hdr)
        .header("x-agentgate-saved-tokens", saved_hdr)
        .body(out_body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn async_stream_passthrough<S, FDone>(
    mut inner: S,
    on_done: FDone,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: futures_util::Stream<Item = reqwest::Result<Bytes>> + Unpin + Send + 'static,
    FDone: FnOnce(UsageCounts) + Send + 'static,
{
    let mut observer = PassiveSseUsageObserver::default();
    let mut done_cb = Some(on_done);
    futures_util::stream::poll_fn(move |cx| match inner.poll_next_unpin(cx) {
        std::task::Poll::Ready(Some(Ok(bytes))) => {
            observer.observe(&bytes);
            std::task::Poll::Ready(Some(Ok(bytes)))
        }
        std::task::Poll::Ready(Some(Err(e))) => {
            if let Some(cb) = done_cb.take() {
                cb(observer.usage);
            }
            std::task::Poll::Ready(Some(Err(std::io::Error::other(e.to_string()))))
        }
        std::task::Poll::Ready(None) => {
            if let Some(cb) = done_cb.take() {
                cb(observer.usage);
            }
            std::task::Poll::Ready(None)
        }
        std::task::Poll::Pending => std::task::Poll::Pending,
    })
}

fn async_stream_oai_to_anth<S, FDone>(
    mut inner: S,
    model: String,
    on_done: FDone,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: futures_util::Stream<Item = reqwest::Result<Bytes>> + Unpin + Send + 'static,
    FDone: FnOnce(UsageCounts) + Send + 'static,
{
    let mut xform = OpenAiToAnthropicSse::new(model);
    let mut done_cb = Some(on_done);
    let mut flushed_tail = false;
    futures_util::stream::poll_fn(move |cx| {
        loop {
            if flushed_tail {
                return std::task::Poll::Ready(None);
            }
            match inner.poll_next_unpin(cx) {
                std::task::Poll::Ready(Some(Ok(bytes))) => {
                    let s = xform.push_bytes(&bytes);
                    if !s.is_empty() {
                        return std::task::Poll::Ready(Some(Ok(Bytes::from(s))));
                    }
                }
                std::task::Poll::Ready(Some(Err(e))) => {
                    flushed_tail = true;
                    if let Some(cb) = done_cb.take() {
                        cb(xform.usage);
                    }
                    return std::task::Poll::Ready(Some(Err(std::io::Error::other(e.to_string()))));
                }
                std::task::Poll::Ready(None) => {
                    flushed_tail = true;
                    let tail = xform.finish();
                    if let Some(cb) = done_cb.take() {
                        cb(xform.usage);
                    }
                    if tail.is_empty() {
                        return std::task::Poll::Ready(None);
                    }
                    return std::task::Poll::Ready(Some(Ok(Bytes::from(tail))));
                }
                std::task::Poll::Pending => return std::task::Poll::Pending,
            }
        }
    })
}

fn async_stream_anth_to_oai<S, FDone>(
    mut inner: S,
    model: String,
    on_done: FDone,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    S: futures_util::Stream<Item = reqwest::Result<Bytes>> + Unpin + Send + 'static,
    FDone: FnOnce(UsageCounts) + Send + 'static,
{
    let mut xform = AnthropicToOpenAiSse::new(model);
    let mut done_cb = Some(on_done);
    let mut flushed_tail = false;
    futures_util::stream::poll_fn(move |cx| {
        loop {
            if flushed_tail {
                return std::task::Poll::Ready(None);
            }
            match inner.poll_next_unpin(cx) {
                std::task::Poll::Ready(Some(Ok(bytes))) => {
                    let s = xform.push_bytes(&bytes);
                    if !s.is_empty() {
                        return std::task::Poll::Ready(Some(Ok(Bytes::from(s))));
                    }
                }
                std::task::Poll::Ready(Some(Err(e))) => {
                    flushed_tail = true;
                    if let Some(cb) = done_cb.take() {
                        cb(xform.usage);
                    }
                    return std::task::Poll::Ready(Some(Err(std::io::Error::other(e.to_string()))));
                }
                std::task::Poll::Ready(None) => {
                    flushed_tail = true;
                    let tail = xform.finish();
                    if let Some(cb) = done_cb.take() {
                        cb(xform.usage);
                    }
                    if tail.is_empty() {
                        return std::task::Poll::Ready(None);
                    }
                    return std::task::Poll::Ready(Some(Ok(Bytes::from(tail))));
                }
                std::task::Poll::Pending => return std::task::Poll::Pending,
            }
        }
    })
}

fn prepare_outbound_body(
    inbound_kind: ProviderKind,
    outbound_kind: ProviderKind,
    cleaned_body: &Value,
    target_model: &str,
) -> Value {
    match (inbound_kind, outbound_kind) {
        (ProviderKind::Anthropic, ProviderKind::Anthropic) => {
            let mut b = cleaned_body.clone();
            b["model"] = json!(target_model);
            sanitize_for_anthropic(&mut b);
            b
        }
        (ProviderKind::OpenAi, ProviderKind::OpenAi) => {
            let mut b = cleaned_body.clone();
            b["model"] = json!(target_model);
            b
        }
        (ProviderKind::Anthropic, ProviderKind::OpenAi) => {
            anthropic_to_openai_req(cleaned_body, target_model)
        }
        (ProviderKind::OpenAi, ProviderKind::Anthropic) => {
            openai_to_anthropic_req(cleaned_body, target_model)
        }
    }
}

fn build_upstream_url(provider: &ProviderConfig) -> String {
    let base = provider.base_url.trim_end_matches('/');
    match provider.kind {
        ProviderKind::Anthropic => {
            if base.ends_with("/v1") {
                format!("{base}/messages")
            } else {
                format!("{base}/v1/messages")
            }
        }
        ProviderKind::OpenAi => format!("{base}/chat/completions"),
    }
}

fn push_spec(chain: &mut Vec<(usize, String)>, cfg: &GatewayConfig, spec: &str) {
    if let Some(pair) = parse_route_spec(cfg, spec)
        && !chain.contains(&pair)
    {
        chain.push(pair);
    }
}

fn resolve_route_chain(
    cfg: &GatewayConfig,
    inbound_kind: ProviderKind,
    payload: &Value,
    requested_model: &str,
    approx_tokens: usize,
) -> Vec<(usize, String)> {
    let mut chain: Vec<(usize, String)> = Vec::new();

    // 1. Explicit `"provider,model"` passed directly in `model` field!
    if requested_model.contains(',') {
        push_spec(&mut chain, cfg, requested_model);
    }

    // 2. Scenario routing rules (claude-code-router style).
    if chain.is_empty() {
        let wants_thinking = payload
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(|t| t.as_str())
            == Some("enabled")
            || payload.get("reasoning_effort").is_some();
        let is_background = {
            let m = requested_model.to_ascii_lowercase();
            m.contains("haiku") || m.contains("flash") || m.contains("mini") || m.contains("nano")
        };

        if approx_tokens >= cfg.router.long_context_threshold_tokens
            && let Some(lc) = &cfg.router.long_context
        {
            push_spec(&mut chain, cfg, lc);
        }
        if chain.is_empty()
            && wants_thinking
            && let Some(th) = &cfg.router.think
        {
            push_spec(&mut chain, cfg, th);
        }
        if chain.is_empty()
            && is_background
            && let Some(bg) = &cfg.router.background
        {
            push_spec(&mut chain, cfg, bg);
        }
        if chain.is_empty() && !cfg.router.default.trim().is_empty() {
            push_spec(&mut chain, cfg, &cfg.router.default);
        }
    }

    // 3. Auto-match provider by model list or protocol kind when `router.default` is unset.
    if chain.is_empty() {
        if let Some(idx) = cfg
            .providers
            .iter()
            .position(|p| p.models.iter().any(|m| m == requested_model))
        {
            chain.push((idx, requested_model.to_string()));
        } else if let Some(idx) = cfg.providers.iter().position(|p| p.kind == inbound_kind) {
            chain.push((idx, requested_model.to_string()));
        } else if !cfg.providers.is_empty() {
            chain.push((0, requested_model.to_string()));
        }
    }

    // 4. Append configured fallbacks for resilient automatic failover.
    for fb in &cfg.router.fallbacks {
        push_spec(&mut chain, cfg, fb);
    }

    chain
}

fn parse_route_spec(cfg: &GatewayConfig, spec: &str) -> Option<(usize, String)> {
    let (prov_name, model) = spec.split_once(',')?;
    let prov_trim = prov_name.trim();
    let model_trim = model.trim();
    if model_trim.is_empty() {
        return None;
    }
    let idx = cfg
        .providers
        .iter()
        .position(|p| p.name.eq_ignore_ascii_case(prov_trim))?;
    Some((idx, model_trim.to_string()))
}

fn effective_clean_config(base: &CleanConfig, headers: &HeaderMap) -> CleanConfig {
    let mut cfg = base.clone();
    if let Ok(env_lvl) = std::env::var("GATE_CLEAN")
        && let Ok(lvl) = env_lvl.parse::<Level>()
    {
        cfg.level = lvl;
    }
    if let Some(hdr) = headers.get("x-gate-clean").and_then(|v| v.to_str().ok())
        && let Ok(lvl) = hdr.parse::<Level>()
    {
        cfg.level = lvl;
    }
    cfg
}

fn extract_caller_key(headers: &HeaderMap) -> Option<String> {
    if let Some(k) = headers.get("x-api-key").and_then(|v| v.to_str().ok())
        && !k.trim().is_empty()
    {
        return Some(k.trim().to_string());
    }
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && let Some(tok) = auth.strip_prefix("Bearer ")
        && !tok.trim().is_empty()
    {
        return Some(tok.trim().to_string());
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn record_telemetry(
    stats: &StatsStore,
    inbound_kind: ProviderKind,
    requested_model: &str,
    routed_provider: &str,
    routed_model: &str,
    status: u16,
    latency_ms: u64,
    clean_rep: &CleanReport,
    usage: UsageCounts,
    failovers: u64,
) {
    let price = lookup_price(routed_model);
    let cost_usd = price.cost_usd(
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
        usage.cache_creation_tokens,
    );
    let saved_usd = price.saved_usd(clean_rep.est_tokens_saved as u64);
    let alerts: Vec<String> = clean_rep
        .scan_warnings
        .iter()
        .map(|w| w.detail.clone())
        .collect();
    let ev = RequestEvent {
        timestamp_unix: now_unix(),
        inbound_format: match inbound_kind {
            ProviderKind::Anthropic => "anthropic".to_string(),
            ProviderKind::OpenAi => "openai".to_string(),
        },
        requested_model: requested_model.to_string(),
        routed_provider: routed_provider.to_string(),
        routed_model: routed_model.to_string(),
        status,
        latency_ms,
        raw_chars: clean_rep.raw_chars,
        cleaned_chars: clean_rep.cleaned_chars,
        est_tokens_saved: clean_rep.est_tokens_saved as u64,
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        cache_read_tokens: usage.cache_read_tokens,
        cost_usd,
        saved_usd,
    };
    stats.record_request(ev, failovers, alerts);
}

fn json_error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "type": "agentgate_error",
                "message": message
            }
        })),
    )
        .into_response()
}
