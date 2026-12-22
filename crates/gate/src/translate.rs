//! Bidirectional protocol translation (including streaming SSE) between
//! Anthropic Messages (`/v1/messages`) and OpenAI Chat Completions (`/v1/chat/completions`).

use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UsageCounts {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_creation_tokens: u64,
}

/// Remove unsigned `thinking` blocks before sending to real Anthropic API
/// (allows hot-swapping between DeepSeek/OpenAI reasoning models and Claude mid-session).
pub fn sanitize_for_anthropic(body: &mut Value) {
    let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) else {
        return;
    };
    for msg in msgs {
        if let Some(arr) = msg.get_mut("content").and_then(|c| c.as_array_mut()) {
            arr.retain(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("thinking") {
                    b.get("signature")
                        .and_then(|s| s.as_str())
                        .is_some_and(|s| !s.is_empty() && s != "agentgate_unsigned")
                } else {
                    true
                }
            });
        }
    }
}

/// Convert an Anthropic `/v1/messages` request payload into an OpenAI `/v1/chat/completions` payload.
pub fn anthropic_to_openai_req(anth: &Value, target_model: &str) -> Value {
    let mut oai_msgs: Vec<Value> = Vec::new();

    // 1. System prompt
    if let Some(sys) = anth.get("system") {
        let sys_txt = match sys {
            Value::String(s) => s.clone(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n\n"),
            _ => String::new(),
        };
        if !sys_txt.is_empty() {
            oai_msgs.push(json!({"role": "system", "content": sys_txt}));
        }
    }

    // 2. Messages
    if let Some(msgs) = anth.get("messages").and_then(|m| m.as_array()) {
        for msg in msgs {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            match msg.get("content") {
                Some(Value::String(s)) => {
                    oai_msgs.push(json!({"role": role, "content": s}));
                }
                Some(Value::Array(blocks)) => {
                    if role == "assistant" {
                        let mut text_parts: Vec<&str> = Vec::new();
                        let mut tool_calls: Vec<Value> = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|t| t.as_str()) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                                        text_parts.push(t);
                                    }
                                }
                                Some("tool_use") => {
                                    let id = b
                                        .get("id")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("call_0");
                                    let name = b
                                        .get("name")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("tool");
                                    let args = serde_json::to_string(
                                        b.get("input").unwrap_or(&json!({})),
                                    )
                                    .unwrap_or_else(|_| "{}".to_string());
                                    tool_calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": args
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let joined = text_parts.join("");
                        let mut obj = Map::new();
                        obj.insert("role".to_string(), json!("assistant"));
                        if joined.is_empty() && !tool_calls.is_empty() {
                            obj.insert("content".to_string(), Value::Null);
                        } else {
                            obj.insert("content".to_string(), json!(joined));
                        }
                        if !tool_calls.is_empty() {
                            obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
                        }
                        oai_msgs.push(Value::Object(obj));
                    } else {
                        // User turn: emit `role: "tool"` messages first, then any user text/images.
                        let mut user_parts: Vec<Value> = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|t| t.as_str()) {
                                Some("tool_result") => {
                                    let id = b
                                        .get("tool_use_id")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("call_0");
                                    let txt = extract_tool_result_text(b.get("content"));
                                    oai_msgs.push(json!({
                                        "role": "tool",
                                        "tool_call_id": id,
                                        "content": txt
                                    }));
                                }
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                                        user_parts.push(json!({"type": "text", "text": t}));
                                    }
                                }
                                Some("image") => {
                                    if let Some(src) = b.get("source")
                                        && src.get("type").and_then(|t| t.as_str()) == Some("base64")
                                    {
                                        let mt = src
                                            .get("media_type")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("image/png");
                                        let data = src
                                            .get("data")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("");
                                        user_parts.push(json!({
                                            "type": "image_url",
                                            "image_url": {"url": format!("data:{mt};base64,{data}")}
                                        }));
                                    }
                                }
                                _ => {}
                            }
                        }
                        if user_parts.len() == 1
                            && user_parts[0].get("type").and_then(|t| t.as_str()) == Some("text")
                        {
                            oai_msgs.push(json!({
                                "role": "user",
                                "content": user_parts[0]["text"].clone()
                            }));
                        } else if !user_parts.is_empty() {
                            oai_msgs.push(json!({
                                "role": "user",
                                "content": user_parts
                            }));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let stream = anth
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);

    let mut out = Map::new();
    out.insert("model".to_string(), json!(target_model));
    out.insert("messages".to_string(), Value::Array(oai_msgs));
    out.insert("stream".to_string(), json!(stream));
    if stream {
        out.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    if let Some(mt) = anth.get("max_tokens").and_then(|x| x.as_u64()) {
        out.insert("max_tokens".to_string(), json!(mt));
    }
    if let Some(temp) = anth.get("temperature") {
        out.insert("temperature".to_string(), temp.clone());
    }
    if let Some(tp) = anth.get("top_p") {
        out.insert("top_p".to_string(), tp.clone());
    }
    if let Some(stops) = anth.get("stop_sequences") {
        out.insert("stop".to_string(), stops.clone());
    }

    // Tools
    if let Some(tools) = anth.get("tools").and_then(|t| t.as_array()) {
        let mut oai_tools = Vec::new();
        for t in tools {
            if let Some(name) = t.get("name").and_then(|n| n.as_str()) {
                let desc = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
                let schema = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                oai_tools.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema
                    }
                }));
            }
        }
        if !oai_tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(oai_tools));
        }
    }

    if let Some(tc) = anth.get("tool_choice") {
        match tc.get("type").and_then(|t| t.as_str()) {
            Some("auto") => {
                out.insert("tool_choice".to_string(), json!("auto"));
            }
            Some("any") => {
                out.insert("tool_choice".to_string(), json!("required"));
            }
            Some("none") => {
                out.insert("tool_choice".to_string(), json!("none"));
            }
            Some("tool") => {
                if let Some(name) = tc.get("name").and_then(|n| n.as_str()) {
                    out.insert(
                        "tool_choice".to_string(),
                        json!({"type": "function", "function": {"name": name}}),
                    );
                }
            }
            _ => {}
        }
    }

    Value::Object(out)
}

/// Convert an OpenAI non-streaming Chat Completion response into an Anthropic Message response.
pub fn openai_to_anthropic_resp(oai: &Value, model: &str) -> (Value, UsageCounts) {
    let id = oai
        .get("id")
        .and_then(|x| x.as_str())
        .unwrap_or("msg_agentgate");
    let choice = oai
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first());

    let mut content: Vec<Value> = Vec::new();
    let mut finish_reason = "stop";

    if let Some(ch) = choice {
        finish_reason = ch
            .get("finish_reason")
            .and_then(|f| f.as_str())
            .unwrap_or("stop");
        if let Some(msg) = ch.get("message") {
            if let Some(rc) = msg.get("reasoning_content").and_then(|r| r.as_str())
                && !rc.is_empty()
            {
                content.push(json!({
                    "type": "thinking",
                    "thinking": rc,
                    "signature": "agentgate_unsigned"
                }));
            }
            if let Some(txt) = msg.get("content").and_then(|c| c.as_str())
                && !txt.is_empty()
            {
                content.push(json!({"type": "text", "text": txt}));
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()) {
                for tc in tcs {
                    let tc_id = tc.get("id").and_then(|x| x.as_str()).unwrap_or("toolu_0");
                    let func = tc.get("function").unwrap_or(&Value::Null);
                    let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("tool");
                    let args_raw = func
                        .get("arguments")
                        .and_then(|a| a.as_str())
                        .unwrap_or("{}");
                    let input: Value =
                        serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                    content.push(json!({
                        "type": "tool_use",
                        "id": tc_id,
                        "name": name,
                        "input": input
                    }));
                }
            }
        }
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }

    let stop_reason = map_oai_finish_reason(finish_reason);
    let usage = extract_usage_from_openai(oai);

    let anth = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_input_tokens": usage.cache_read_tokens,
            "cache_creation_input_tokens": usage.cache_creation_tokens
        }
    });
    (anth, usage)
}

/// Convert an OpenAI `/v1/chat/completions` request into an Anthropic `/v1/messages` request.
pub fn openai_to_anthropic_req(oai: &Value, target_model: &str) -> Value {
    let mut sys_parts: Vec<String> = Vec::new();
    let mut anth_msgs: Vec<Value> = Vec::new();

    if let Some(msgs) = oai.get("messages").and_then(|m| m.as_array()) {
        for msg in msgs {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            match role {
                "system" | "developer" => {
                    let s = extract_oai_content_text(msg.get("content"));
                    if !s.is_empty() {
                        sys_parts.push(s);
                    }
                }
                "tool" => {
                    let id = msg
                        .get("tool_call_id")
                        .and_then(|x| x.as_str())
                        .unwrap_or("call_0");
                    let txt = extract_oai_content_text(msg.get("content"));
                    let block = json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": txt
                    });
                    push_or_merge_anth_msg(&mut anth_msgs, "user", block);
                }
                "assistant" => {
                    let txt = extract_oai_content_text(msg.get("content"));
                    if !txt.is_empty() {
                        push_or_merge_anth_msg(
                            &mut anth_msgs,
                            "assistant",
                            json!({"type": "text", "text": txt}),
                        );
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()) {
                        for tc in tcs {
                            let id = tc.get("id").and_then(|x| x.as_str()).unwrap_or("toolu_0");
                            let func = tc.get("function").unwrap_or(&Value::Null);
                            let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("tool");
                            let args_raw = func
                                .get("arguments")
                                .and_then(|a| a.as_str())
                                .unwrap_or("{}");
                            let input: Value =
                                serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                            push_or_merge_anth_msg(
                                &mut anth_msgs,
                                "assistant",
                                json!({
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": input
                                }),
                            );
                        }
                    }
                }
                _ => {
                    let txt = extract_oai_content_text(msg.get("content"));
                    push_or_merge_anth_msg(
                        &mut anth_msgs,
                        "user",
                        json!({"type": "text", "text": txt}),
                    );
                }
            }
        }
    }

    let max_tokens = oai
        .get("max_completion_tokens")
        .or_else(|| oai.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(8192);
    let stream = oai.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);

    let mut out = Map::new();
    out.insert("model".to_string(), json!(target_model));
    out.insert("max_tokens".to_string(), json!(max_tokens));
    out.insert("messages".to_string(), Value::Array(anth_msgs));
    out.insert("stream".to_string(), json!(stream));

    if !sys_parts.is_empty() {
        out.insert("system".to_string(), json!(sys_parts.join("\n\n")));
    }
    if let Some(temp) = oai.get("temperature") {
        out.insert("temperature".to_string(), temp.clone());
    }
    if let Some(tp) = oai.get("top_p") {
        out.insert("top_p".to_string(), tp.clone());
    }
    if let Some(tools) = oai.get("tools").and_then(|t| t.as_array()) {
        let mut anth_tools = Vec::new();
        for t in tools {
            if let Some(f) = t.get("function")
                && let Some(name) = f.get("name").and_then(|n| n.as_str())
            {
                let desc = f.get("description").and_then(|d| d.as_str()).unwrap_or("");
                let params = f
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                anth_tools.push(json!({
                    "name": name,
                    "description": desc,
                    "input_schema": params
                }));
            }
        }
        if !anth_tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(anth_tools));
        }
    }

    Value::Object(out)
}

/// Convert an Anthropic non-streaming Message response into an OpenAI Chat Completion response.
pub fn anthropic_to_openai_resp(anth: &Value, model: &str) -> (Value, UsageCounts) {
    let id = anth
        .get("id")
        .and_then(|x| x.as_str())
        .unwrap_or("chatcmpl_agentgate");
    let mut text_parts: Vec<&str> = Vec::new();
    let mut reasoning_parts: Vec<&str> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();

    if let Some(blocks) = anth.get("content").and_then(|c| c.as_array()) {
        for b in blocks {
            match b.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(|t| t.as_str()) {
                        text_parts.push(t);
                    }
                }
                Some("thinking") => {
                    if let Some(t) = b.get("thinking").and_then(|t| t.as_str()) {
                        reasoning_parts.push(t);
                    }
                }
                Some("tool_use") => {
                    let tc_id = b.get("id").and_then(|x| x.as_str()).unwrap_or("call_0");
                    let name = b.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                    let args =
                        serde_json::to_string(b.get("input").unwrap_or(&json!({}))).unwrap_or_default();
                    tool_calls.push(json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args}
                    }));
                }
                _ => {}
            }
        }
    }

    let finish_reason = match anth.get("stop_reason").and_then(|s| s.as_str()) {
        Some("tool_use") => "tool_calls",
        Some("max_tokens") => "length",
        _ => "stop",
    };

    let usage = extract_usage_from_anthropic(anth);
    let total_prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens;

    let mut msg = Map::new();
    msg.insert("role".to_string(), json!("assistant"));
    let joined = text_parts.join("");
    if joined.is_empty() && !tool_calls.is_empty() {
        msg.insert("content".to_string(), Value::Null);
    } else {
        msg.insert("content".to_string(), json!(joined));
    }
    if !reasoning_parts.is_empty() {
        msg.insert(
            "reasoning_content".to_string(),
            json!(reasoning_parts.join("\n")),
        );
    }
    if !tool_calls.is_empty() {
        msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }

    let oai = json!({
        "id": id,
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": total_prompt,
            "completion_tokens": usage.output_tokens,
            "total_tokens": total_prompt + usage.output_tokens,
            "prompt_tokens_details": {
                "cached_tokens": usage.cache_read_tokens
            }
        }
    });
    (oai, usage)
}

pub fn extract_usage_from_openai(v: &Value) -> UsageCounts {
    let Some(u) = v.get("usage") else {
        return UsageCounts::default();
    };
    let prompt_total = u.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let cached = u
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .or_else(|| u.get("prompt_cache_hit_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let output = u
        .get("completion_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    UsageCounts {
        input_tokens: prompt_total.saturating_sub(cached),
        output_tokens: output,
        cache_read_tokens: cached,
        cache_creation_tokens: 0,
    }
}

pub fn extract_usage_from_anthropic(v: &Value) -> UsageCounts {
    let Some(u) = v.get("usage") else {
        return UsageCounts::default();
    };
    UsageCounts {
        input_tokens: u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        output_tokens: u.get("output_tokens").and_then(|x| x.as_u64()).unwrap_or(0),
        cache_read_tokens: u
            .get("cache_read_input_tokens")
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
        cache_creation_tokens: u
            .get("cache_creation_input_tokens")
            .and_then(|x| x.as_u64())
            .unwrap_or(0),
    }
}

/// Stateful incremental SSE converter: OpenAI `chat.completion.chunk` -> Anthropic SSE events.
pub struct OpenAiToAnthropicSse {
    model: String,
    buf: String,
    started: bool,
    finished: bool,
    next_block_idx: usize,
    active_block: ActiveBlock,
    stop_reason: &'static str,
    pub usage: UsageCounts,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
    Tool { block_idx: usize, oai_tool_idx: u64 },
}

impl OpenAiToAnthropicSse {
    pub fn new(model: String) -> Self {
        Self {
            model,
            buf: String::new(),
            started: false,
            finished: false,
            next_block_idx: 0,
            active_block: ActiveBlock::None,
            stop_reason: "end_turn",
            usage: UsageCounts::default(),
        }
    }

    pub fn push_bytes(&mut self, chunk: &[u8]) -> String {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        let mut out = String::new();
        while let Some(nl) = self.buf.find('\n') {
            let line = self.buf[..nl].trim_end_matches('\r').to_string();
            self.buf.drain(..=nl);
            if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if payload == "[DONE]" {
                    self.emit_finish(&mut out);
                } else if !payload.is_empty()
                    && let Ok(val) = serde_json::from_str::<Value>(payload)
                {
                    self.handle_chunk(&val, &mut out);
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if !self.buf.trim().is_empty() {
            let rem = std::mem::take(&mut self.buf);
            if let Some(data) = rem.trim().strip_prefix("data:")
                && data.trim() != "[DONE]"
                && let Ok(val) = serde_json::from_str::<Value>(data.trim())
            {
                self.handle_chunk(&val, &mut out);
            }
        }
        self.emit_finish(&mut out);
        out
    }

    fn ensure_started(&mut self, id: &str, out: &mut String) {
        if self.started {
            return;
        }
        self.started = true;
        let ev = json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        });
        write_sse(out, "message_start", &ev);
    }

    fn close_active(&mut self, out: &mut String) {
        let idx = match self.active_block {
            ActiveBlock::None => return,
            ActiveBlock::Thinking(i) | ActiveBlock::Text(i) | ActiveBlock::Tool { block_idx: i, .. } => i,
        };
        write_sse(
            out,
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": idx}),
        );
        self.active_block = ActiveBlock::None;
    }

    fn handle_chunk(&mut self, val: &Value, out: &mut String) {
        let id = val
            .get("id")
            .and_then(|x| x.as_str())
            .unwrap_or("msg_agentgate");
        self.ensure_started(id, out);

        if val.get("usage").is_some() && !val["usage"].is_null() {
            let u = extract_usage_from_openai(val);
            if u.input_tokens > 0 || u.output_tokens > 0 || u.cache_read_tokens > 0 {
                self.usage = u;
            }
        }

        let Some(choice) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        else {
            return;
        };

        if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            self.stop_reason = map_oai_finish_reason(fr);
        }

        let Some(delta) = choice.get("delta") else {
            return;
        };

        // 1. Reasoning delta
        if let Some(rc) = delta.get("reasoning_content").and_then(|r| r.as_str())
            && !rc.is_empty()
        {
            let idx = match self.active_block {
                ActiveBlock::Thinking(i) => i,
                _ => {
                    self.close_active(out);
                    let i = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.active_block = ActiveBlock::Thinking(i);
                    write_sse(
                        out,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {"type": "thinking", "thinking": ""}
                        }),
                    );
                    i
                }
            };
            write_sse(
                out,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "thinking_delta", "thinking": rc}
                }),
            );
        }

        // 2. Text delta
        if let Some(txt) = delta.get("content").and_then(|c| c.as_str())
            && !txt.is_empty()
        {
            let idx = match self.active_block {
                ActiveBlock::Text(i) => i,
                _ => {
                    self.close_active(out);
                    let i = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.active_block = ActiveBlock::Text(i);
                    write_sse(
                        out,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {"type": "text", "text": ""}
                        }),
                    );
                    i
                }
            };
            write_sse(
                out,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "text_delta", "text": txt}
                }),
            );
        }

        // 3. Tool call deltas
        if let Some(tcs) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                let oai_idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                let func = tc.get("function").unwrap_or(&Value::Null);
                let new_name = func.get("name").and_then(|n| n.as_str());
                let new_id = tc.get("id").and_then(|i| i.as_str());

                let idx = match self.active_block {
                    ActiveBlock::Tool {
                        block_idx,
                        oai_tool_idx,
                    } if oai_tool_idx == oai_idx && new_id.is_none() => block_idx,
                    _ => {
                        self.close_active(out);
                        let i = self.next_block_idx;
                        self.next_block_idx += 1;
                        self.active_block = ActiveBlock::Tool {
                            block_idx: i,
                            oai_tool_idx: oai_idx,
                        };
                        write_sse(
                            out,
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": i,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": new_id.unwrap_or(&format!("toolu_{i}")),
                                    "name": new_name.unwrap_or("tool"),
                                    "input": {}
                                }
                            }),
                        );
                        self.stop_reason = "tool_use";
                        i
                    }
                };

                if let Some(args_part) = func.get("arguments").and_then(|a| a.as_str())
                    && !args_part.is_empty()
                {
                    write_sse(
                        out,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": args_part}
                        }),
                    );
                }
            }
        }
    }

    fn emit_finish(&mut self, out: &mut String) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.ensure_started("msg_agentgate", out);
        self.close_active(out);
        write_sse(
            out,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason, "stop_sequence": Value::Null},
                "usage": {
                    "input_tokens": self.usage.input_tokens,
                    "output_tokens": self.usage.output_tokens,
                    "cache_read_input_tokens": self.usage.cache_read_tokens
                }
            }),
        );
        write_sse(out, "message_stop", &json!({"type": "message_stop"}));
    }
}

/// Stateful incremental SSE converter: Anthropic SSE events -> OpenAI `chat.completion.chunk` SSE.
pub struct AnthropicToOpenAiSse {
    model: String,
    id: String,
    buf: String,
    tool_count: usize,
    active_tool_oai_idx: Option<usize>,
    done: bool,
    pub usage: UsageCounts,
}

impl AnthropicToOpenAiSse {
    pub fn new(model: String) -> Self {
        Self {
            model,
            id: "chatcmpl_agentgate".to_string(),
            buf: String::new(),
            tool_count: 0,
            active_tool_oai_idx: None,
            done: false,
            usage: UsageCounts::default(),
        }
    }

    pub fn push_bytes(&mut self, chunk: &[u8]) -> String {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        let mut out = String::new();
        while let Some(nl) = self.buf.find('\n') {
            let line = self.buf[..nl].trim_end_matches('\r').to_string();
            self.buf.drain(..=nl);
            if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if !payload.is_empty()
                    && let Ok(val) = serde_json::from_str::<Value>(payload)
                {
                    self.handle_event(&val, &mut out);
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.done {
            return String::new();
        }
        self.done = true;
        "data: [DONE]\n\n".to_string()
    }

    fn handle_event(&mut self, val: &Value, out: &mut String) {
        match val.get("type").and_then(|t| t.as_str()) {
            Some("message_start") => {
                if let Some(msg) = val.get("message") {
                    if let Some(id) = msg.get("id").and_then(|x| x.as_str()) {
                        self.id = id.to_string();
                    }
                    let u = extract_usage_from_anthropic(msg);
                    self.merge_usage(u);
                }
                self.emit_oai_chunk(out, json!({"role": "assistant", "content": ""}), Value::Null, None);
            }
            Some("content_block_start") => {
                if let Some(cb) = val.get("content_block")
                    && cb.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                {
                    let idx = self.tool_count;
                    self.tool_count += 1;
                    self.active_tool_oai_idx = Some(idx);
                    let id = cb.get("id").and_then(|x| x.as_str()).unwrap_or("call_0");
                    let name = cb.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                    self.emit_oai_chunk(
                        out,
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": ""}
                            }]
                        }),
                        Value::Null,
                        None,
                    );
                } else {
                    self.active_tool_oai_idx = None;
                }
            }
            Some("content_block_delta") => {
                if let Some(delta) = val.get("delta") {
                    match delta.get("type").and_then(|t| t.as_str()) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(|x| x.as_str()) {
                                self.emit_oai_chunk(out, json!({"content": t}), Value::Null, None);
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(t) = delta.get("thinking").and_then(|x| x.as_str()) {
                                self.emit_oai_chunk(
                                    out,
                                    json!({"reasoning_content": t}),
                                    Value::Null,
                                    None,
                                );
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(part) = delta.get("partial_json").and_then(|x| x.as_str())
                                && let Some(idx) = self.active_tool_oai_idx
                            {
                                self.emit_oai_chunk(
                                    out,
                                    json!({
                                        "tool_calls": [{
                                            "index": idx,
                                            "function": {"arguments": part}
                                        }]
                                    }),
                                    Value::Null,
                                    None,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some("message_delta") => {
                let u = extract_usage_from_anthropic(val);
                self.merge_usage(u);
                let fr = match val
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(|s| s.as_str())
                {
                    Some("tool_use") => "tool_calls",
                    Some("max_tokens") => "length",
                    _ => "stop",
                };
                let total_prompt = self.usage.input_tokens
                    + self.usage.cache_read_tokens
                    + self.usage.cache_creation_tokens;
                let usage_json = json!({
                    "prompt_tokens": total_prompt,
                    "completion_tokens": self.usage.output_tokens,
                    "total_tokens": total_prompt + self.usage.output_tokens,
                    "prompt_tokens_details": {"cached_tokens": self.usage.cache_read_tokens}
                });
                self.emit_oai_chunk(out, json!({}), json!(fr), Some(usage_json));
            }
            Some("message_stop") => {
                if !self.done {
                    self.done = true;
                    out.push_str("data: [DONE]\n\n");
                }
            }
            _ => {}
        }
    }

    fn emit_oai_chunk(
        &self,
        out: &mut String,
        delta: Value,
        finish_reason: Value,
        usage: Option<Value>,
    ) {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason
            }]
        });
        if let Some(u) = usage {
            chunk["usage"] = u;
        }
        out.push_str("data: ");
        out.push_str(&serde_json::to_string(&chunk).unwrap_or_default());
        out.push_str("\n\n");
    }

    fn merge_usage(&mut self, u: UsageCounts) {
        if u.input_tokens > 0 {
            self.usage.input_tokens = u.input_tokens;
        }
        if u.output_tokens > 0 {
            self.usage.output_tokens = u.output_tokens;
        }
        if u.cache_read_tokens > 0 {
            self.usage.cache_read_tokens = u.cache_read_tokens;
        }
        if u.cache_creation_tokens > 0 {
            self.usage.cache_creation_tokens = u.cache_creation_tokens;
        }
    }
}

/// Passive SSE observer for native pass-through streams (zero mutation, extracts usage metrics).
#[derive(Default)]
pub struct PassiveSseUsageObserver {
    buf: String,
    pub usage: UsageCounts,
}

impl PassiveSseUsageObserver {
    pub fn observe(&mut self, chunk: &[u8]) {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        while let Some(nl) = self.buf.find('\n') {
            let line = self.buf[..nl].trim_end_matches('\r').to_string();
            self.buf.drain(..=nl);
            if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if payload.contains("\"usage\"")
                    && let Ok(val) = serde_json::from_str::<Value>(payload)
                {
                    if let Some(msg) = val.get("message") {
                        let u = extract_usage_from_anthropic(msg);
                        self.merge(u);
                    } else if val.get("type").and_then(|t| t.as_str()) == Some("message_delta") {
                        let u = extract_usage_from_anthropic(&val);
                        self.merge(u);
                    } else {
                        let u = extract_usage_from_openai(&val);
                        self.merge(u);
                    }
                }
            }
        }
    }

    fn merge(&mut self, u: UsageCounts) {
        if u.input_tokens > 0 {
            self.usage.input_tokens = u.input_tokens;
        }
        if u.output_tokens > 0 {
            self.usage.output_tokens = u.output_tokens;
        }
        if u.cache_read_tokens > 0 {
            self.usage.cache_read_tokens = u.cache_read_tokens;
        }
        if u.cache_creation_tokens > 0 {
            self.usage.cache_creation_tokens = u.cache_creation_tokens;
        }
    }
}

fn write_sse(out: &mut String, event: &str, data: &Value) {
    out.push_str("event: ");
    out.push_str(event);
    out.push_str("\ndata: ");
    out.push_str(&serde_json::to_string(data).unwrap_or_default());
    out.push_str("\n\n");
}

fn map_oai_finish_reason(fr: &str) -> &'static str {
    match fr {
        "tool_calls" | "function_call" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn extract_tool_result_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn extract_oai_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn push_or_merge_anth_msg(msgs: &mut Vec<Value>, role: &str, block: Value) {
    if let Some(last) = msgs.last_mut()
        && last.get("role").and_then(|r| r.as_str()) == Some(role)
        && let Some(arr) = last.get_mut("content").and_then(|c| c.as_array_mut())
    {
        arr.push(block);
        return;
    }
    msgs.push(json!({
        "role": role,
        "content": [block]
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_anthropic_tools_to_openai_and_streaming_back() {
        let anth = json!({
            "model": "claude-sonnet-4-5",
            "system": "Be concise",
            "stream": true,
            "tools": [{
                "name": "bash",
                "description": "run cmd",
                "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }],
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "Cargo.toml"}
                ]}
            ]
        });
        let oai = anthropic_to_openai_req(&anth, "deepseek-chat");
        assert_eq!(oai["model"], "deepseek-chat");
        assert_eq!(oai["messages"][0]["role"], "system");
        assert_eq!(oai["messages"][2]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(oai["messages"][3]["role"], "tool");
        assert_eq!(oai["stream_options"]["include_usage"], true);

        let mut sse = OpenAiToAnthropicSse::new("deepseek-chat".to_string());
        let chunk1 = b"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"Found \"}}]}\n\n";
        let chunk2 = b"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_9\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"pwd\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\ndata: [DONE]\n\n";
        let mut out = sse.push_bytes(chunk1);
        out.push_str(&sse.push_bytes(chunk2));
        assert!(out.contains("event: message_start"));
        assert!(out.contains("\"text_delta\""));
        assert!(out.contains("\"input_json_delta\""));
        assert!(out.contains("\"stop_reason\":\"tool_use\""));
        assert_eq!(sse.usage.input_tokens, 40);
        assert_eq!(sse.usage.cache_read_tokens, 60);
        assert_eq!(sse.usage.output_tokens, 20);
    }
}
