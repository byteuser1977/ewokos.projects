//! OpenAI Chat Completions adapter (DeepSeek compatible).
//!
//! - Sends `stream: true` requests and parses both SSE (`data:`, multi-line `data:` merging, `[DONE]`, half-line/multi-byte buffering across chunks)
//!   and non-streaming JSON responses;
//! - Merges `content`, `reasoning_content`, and `tool_calls` (incrementally concatenating `id`/`function.name`/`function.arguments` by `index`);
//! - Non-2xx, `error_code != 0`, JSON containing a non-null `error`, and truncated SSE (no `[DONE]` received or invalid event JSON)
//!   all return `AiError::Http` (CLI exit 3); key substrings in error messages are always redacted.

use super::{redact_secret, LlmAdapter, LlmEvent, LlmResponse};
use crate::http::{HttpClient, HttpRequest};
use crate::json::{self, JsonValue};
use crate::tools::ToolSpec;
use crate::types::{AgentOptions, AiError, ContentBlock, Message, Role, ToolCall};
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
// Bounds SSE tool_calls.index before indexing and incrementing; agent caps real calls at 16 per step.
const MAX_SSE_TOOL_CALL_INDEX: usize = 256;
const MAX_ERROR_SNIPPET_CHARS: usize = 200;

pub struct OpenAiAdapter {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub timeout_ms: u64,
}

fn message_content_text(blocks: &[ContentBlock]) -> String {
    let mut s = String::new();
    for b in blocks {
        if let ContentBlock::Text(t) = b {
            if !s.is_empty() {
                s.push('\n');
            }
            s.push_str(t);
        }
    }
    s
}

fn build_openai_messages(messages: &[Message]) -> Vec<JsonValue> {
    let mut out = Vec::new();
    for m in messages {
        match m.role {
            Role::System => out.push(JsonValue::object(alloc::vec![
                ("role", "system".into()),
                ("content", message_content_text(&m.content).into()),
            ])),
            Role::User => out.push(JsonValue::object(alloc::vec![
                ("role", "user".into()),
                ("content", message_content_text(&m.content).into()),
            ])),
            Role::Assistant => {
                let text = message_content_text(&m.content);
                let mut calls = Vec::new();
                for b in &m.content {
                    if let ContentBlock::ToolCall(tc) = b {
                        calls.push(JsonValue::object(alloc::vec![
                            ("id", tc.id.clone().into()),
                            ("type", "function".into()),
                            (
                                "function",
                                JsonValue::object(alloc::vec![
                                    ("name", tc.name.clone().into()),
                                    ("arguments", tc.arguments.clone().into()),
                                ]),
                            ),
                        ]));
                    }
                }
                let mut map = alloc::collections::BTreeMap::new();
                map.insert(
                    "role".to_string(),
                    JsonValue::String("assistant".to_string()),
                );
                if calls.is_empty() {
                    map.insert("content".to_string(), JsonValue::String(text));
                } else {
                    map.insert(
                        "content".to_string(),
                        if text.is_empty() {
                            JsonValue::Null
                        } else {
                            JsonValue::String(text)
                        },
                    );
                    map.insert("tool_calls".to_string(), JsonValue::Array(calls));
                }
                out.push(JsonValue::Object(map));
            }
            Role::Tool => {
                for b in &m.content {
                    if let ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        ..
                    } = b
                    {
                        out.push(JsonValue::object(alloc::vec![
                            ("role", "tool".into()),
                            ("tool_call_id", tool_call_id.clone().into()),
                            ("content", content.clone().into()),
                        ]));
                    }
                }
            }
        }
    }
    out
}

fn build_openai_tools(tools: &[ToolSpec]) -> JsonValue {
    JsonValue::Array(
        tools
            .iter()
            .map(|t| {
                JsonValue::object(alloc::vec![
                    ("type", "function".into()),
                    (
                        "function",
                        JsonValue::object(alloc::vec![
                            ("name", t.name.clone().into()),
                            ("description", t.description.clone().into()),
                            ("parameters", t.parameters.clone()),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

/// Redact secrets on the complete text first, then truncate to `max_chars`:
/// truncating before redaction would leak a key prefix straddling the limit.
fn redact_and_truncate(text: &str, key: &str, max_chars: usize) -> String {
    let redacted = redact_secret(text, key);
    redacted.chars().take(max_chars).collect()
}

fn extract_api_error(v: &JsonValue, key: &str) -> Option<AiError> {
    let err = v.get("error")?;
    if err.is_null() {
        return None;
    }
    let detail = if let Some(msg) = err.get("message").and_then(|m| m.as_str()) {
        msg.to_string()
    } else if let Some(s) = err.as_str() {
        s.to_string()
    } else {
        json::to_string(err)
    };
    let full = alloc::format!("upstream API returned error: {}", detail);
    Some(AiError::Http(redact_and_truncate(
        &full,
        key,
        MAX_ERROR_SNIPPET_CHARS,
    )))
}

fn parse_arguments_value(v: &JsonValue) -> String {
    match v.get("function").and_then(|f| f.get("arguments")) {
        Some(JsonValue::String(s)) => s.clone(),
        Some(other) if !other.is_null() => json::to_string(other),
        _ => String::new(),
    }
}

fn parse_non_stream(text: &str, key: &str) -> Result<LlmResponse, AiError> {
    let v = json::parse(text)
        .map_err(|_| AiError::Http("failed to parse non-streaming response JSON".to_string()))?;
    if let Some(e) = extract_api_error(&v, key) {
        return Err(e);
    }
    let choice = v
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| AiError::Http("response is missing the choices field".to_string()))?;
    let msg = choice.get("message").unwrap_or(choice);
    let content = msg
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let reasoning = msg
        .get("reasoning_content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(|t| t.as_array()) {
        for (idx, item) in arr.iter().enumerate() {
            let name = item
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let id = item
                .get("id")
                .and_then(|i| i.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| alloc::format!("call_{}", idx));
            tool_calls.push(ToolCall {
                id,
                name: name.to_string(),
                arguments: parse_arguments_value(item),
            });
        }
    }
    let stop_reason = choice
        .get("finish_reason")
        .and_then(|f| f.as_str())
        .unwrap_or(if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        })
        .to_string();

    Ok(LlmResponse {
        content,
        reasoning,
        tool_calls,
        stop_reason,
    })
}

fn append_content_value(val: &JsonValue, out: &mut String) {
    match val {
        JsonValue::String(s) => out.push_str(s),
        JsonValue::Array(parts) => {
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
        }
        _ => {}
    }
}

struct SseAccumulator {
    content: String,
    reasoning: String,
    tool_calls: BTreeMap<usize, ToolCall>,
    implicit_index: usize,
    stop_reason: String,
}

impl SseAccumulator {
    fn new() -> Self {
        Self {
            content: String::new(),
            reasoning: String::new(),
            tool_calls: BTreeMap::new(),
            implicit_index: 0,
            stop_reason: String::new(),
        }
    }

    fn process_event(&mut self, data_payload: &str, key: &str) -> Result<bool, AiError> {
        let trimmed = data_payload.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if trimmed == "[DONE]" {
            return Ok(true);
        }
        let v = json::parse(trimmed).map_err(|_| {
            AiError::Http(
                "SSE data event JSON is incomplete or invalid (stream may be truncated)"
                    .to_string(),
            )
        })?;
        if let Some(e) = extract_api_error(&v, key) {
            return Err(e);
        }
        let choice = match v
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            Some(c) => c,
            None => return Ok(false),
        };
        if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            self.stop_reason = fr.to_string();
        }
        let delta = match choice.get("delta").or_else(|| choice.get("message")) {
            Some(d) => d,
            None => return Ok(false),
        };
        if let Some(c) = delta.get("content") {
            append_content_value(c, &mut self.content);
        }
        if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
            self.reasoning.push_str(r);
        }
        if let Some(arr) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for item in arr {
                let idx = match item.get("index").and_then(|i| i.as_u64()) {
                    Some(n) => {
                        let u = usize::try_from(n).map_err(|_| {
                            AiError::Http("SSE tool_calls index is out of range".to_string())
                        })?;
                        if u > MAX_SSE_TOOL_CALL_INDEX {
                            return Err(AiError::Http(alloc::format!(
                                "SSE tool_calls index {} exceeds the supported limit",
                                u
                            )));
                        }
                        // u <= MAX_SSE_TOOL_CALL_INDEX < usize::MAX, so +1 cannot overflow.
                        if u >= self.implicit_index {
                            self.implicit_index = u + 1;
                        }
                        u
                    }
                    None => {
                        if self.implicit_index > MAX_SSE_TOOL_CALL_INDEX {
                            return Err(AiError::Http(
                                "SSE tool_calls count exceeds the supported limit".to_string(),
                            ));
                        }
                        let i = self.implicit_index;
                        self.implicit_index += 1;
                        i
                    }
                };
                let entry = self.tool_calls.entry(idx).or_insert_with(|| ToolCall {
                    id: String::new(),
                    name: String::new(),
                    arguments: String::new(),
                });
                if let Some(id_part) = item.get("id").and_then(|x| x.as_str()) {
                    if !id_part.is_empty() {
                        entry.id.push_str(id_part);
                    }
                }
                if let Some(func) = item.get("function") {
                    if let Some(name_part) = func.get("name").and_then(|x| x.as_str()) {
                        entry.name.push_str(name_part);
                    }
                    if let Some(args_part) = func.get("arguments") {
                        match args_part {
                            JsonValue::String(s) => entry.arguments.push_str(s),
                            other if !other.is_null() => {
                                entry.arguments.push_str(&json::to_string(other))
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    fn finish(self) -> LlmResponse {
        let mut tool_calls = Vec::new();
        for (idx, tc) in self.tool_calls {
            if tc.name.is_empty() {
                continue;
            }
            let id = if tc.id.is_empty() {
                alloc::format!("call_{}", idx)
            } else {
                tc.id
            };
            tool_calls.push(ToolCall {
                id,
                name: tc.name,
                arguments: tc.arguments,
            });
        }
        let stop_reason = if self.stop_reason.is_empty() {
            if tool_calls.is_empty() {
                "stop".to_string()
            } else {
                "tool_calls".to_string()
            }
        } else {
            self.stop_reason
        };
        LlmResponse {
            content: self.content,
            reasoning: self.reasoning,
            tool_calls,
            stop_reason,
        }
    }
}

fn parse_sse(text: &str, key: &str) -> Result<LlmResponse, AiError> {
    let src = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut acc = SseAccumulator::new();
    let mut pending_data: Vec<String> = Vec::new();
    let mut saw_done = false;

    for raw_line in src.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if !pending_data.is_empty() {
                let payload = pending_data.join("\n");
                pending_data.clear();
                if acc.process_event(&payload, key)? {
                    saw_done = true;
                    break;
                }
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let val = rest.strip_prefix(' ').unwrap_or(rest);
            pending_data.push(val.to_string());
        }
        // Other SSE fields (event:/id:/retry:) are ignored
    }

    if !saw_done && !pending_data.is_empty() {
        let payload = pending_data.join("\n");
        pending_data.clear();
        if acc.process_event(&payload, key)? {
            saw_done = true;
        }
    }

    if !saw_done {
        return Err(AiError::Http(
            "SSE stream truncated: [DONE] terminator was not received".to_string(),
        ));
    }

    Ok(acc.finish())
}

/// Lightweight live SSE observer that only extracts reasoning deltas; the canonical response still goes through `parse_sse`.
/// Non-streaming JSON and malformed events are never allowed to change transport/status error precedence.
struct LiveReasoningTracker {
    scan_pos: usize,
    is_sse: Option<bool>,
    pending_payload: String,
    done: bool,
    failed: bool,
}

impl LiveReasoningTracker {
    fn new() -> Self {
        Self {
            scan_pos: 0,
            is_sse: None,
            pending_payload: String::new(),
            done: false,
            failed: false,
        }
    }

    fn dispatch(&mut self, payload: &str, emit: &mut dyn FnMut(LlmEvent)) {
        let trimmed = payload.trim();
        if trimmed.is_empty() || self.done || self.failed {
            return;
        }
        if trimmed == "[DONE]" {
            self.done = true;
            return;
        }
        match json::parse(trimmed) {
            Ok(value) => {
                // Match parse_sse: a non-null `error` aborts processing, so no later reasoning deltas may leak.
                if value.get("error").map(|e| !e.is_null()).unwrap_or(false) {
                    self.failed = true;
                    return;
                }
                let choice = value
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first());
                let delta = choice.and_then(|c| c.get("delta").or_else(|| c.get("message")));
                if let Some(text) = delta
                    .and_then(|d| d.get("reasoning_content"))
                    .and_then(|r| r.as_str())
                {
                    if !text.is_empty() {
                        emit(LlmEvent::ReasoningDelta(text.to_string()));
                    }
                }
            }
            // The canonical parser after HTTP completion produces the contract error and exit code.
            Err(_) => self.failed = true,
        }
    }

    fn process_line(&mut self, line: &str, emit: &mut dyn FnMut(LlmEvent)) {
        if self.done || self.failed {
            return;
        }
        if line.is_empty() {
            if !self.pending_payload.is_empty() {
                let payload = core::mem::take(&mut self.pending_payload);
                self.dispatch(&payload, emit);
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let value = rest.strip_prefix(' ').unwrap_or(rest);
            if !self.pending_payload.is_empty() {
                self.pending_payload.push('\n');
            }
            self.pending_payload.push_str(value);
        }
    }

    fn feed(&mut self, raw: &[u8], emit: &mut dyn FnMut(LlmEvent)) {
        if self.done || self.failed {
            return;
        }
        if self.is_sse.is_none() {
            // Mirror canonical `from_utf8` + `trim_start()` + one BOM strip. If the buffer ends inside an
            // incomplete UTF-8 code point, decode only the complete prefix so Unicode whitespace trims identically.
            let valid_prefix = match core::str::from_utf8(raw) {
                Ok(text) => text,
                Err(err) if err.error_len().is_none() => {
                    match core::str::from_utf8(&raw[..err.valid_up_to()]) {
                        Ok(prefix) => prefix,
                        Err(_) => {
                            self.failed = true;
                            return;
                        }
                    }
                }
                Err(_) => {
                    self.failed = true;
                    return;
                }
            };
            let mut trimmed = valid_prefix.trim_start();
            if let Some(rest) = trimmed.strip_prefix('\u{FEFF}') {
                trimmed = rest;
            }
            if trimmed.is_empty() {
                return;
            }
            self.is_sse = Some(trimmed.as_bytes()[0] != b'{');
            // Byte index of '\n' never splits a UTF-8 code point; offset comes from a suffix of valid_prefix.
            self.scan_pos = valid_prefix.len() - trimmed.len();
        }
        if self.is_sse != Some(true) {
            return;
        }
        while let Some(rel_end) = raw[self.scan_pos..].iter().position(|b| *b == b'\n') {
            let end = self.scan_pos + rel_end;
            let mut line_bytes = &raw[self.scan_pos..end];
            if line_bytes.last() == Some(&b'\r') {
                line_bytes = &line_bytes[..line_bytes.len() - 1];
            }
            self.scan_pos = end + 1;
            match core::str::from_utf8(line_bytes) {
                Ok(line) => self.process_line(line, emit),
                Err(_) => {
                    self.failed = true;
                    break;
                }
            }
            if self.done {
                break;
            }
        }
    }

    fn finish(&mut self, raw: &[u8], emit: &mut dyn FnMut(LlmEvent)) {
        self.feed(raw, emit);
        if self.is_sse != Some(true) || self.done || self.failed {
            return;
        }
        if self.scan_pos < raw.len() {
            let mut tail = &raw[self.scan_pos..];
            if tail.last() == Some(&b'\r') {
                tail = &tail[..tail.len() - 1];
            }
            self.scan_pos = raw.len();
            if let Ok(line) = core::str::from_utf8(tail) {
                self.process_line(line, emit);
            }
        }
        if !self.done && !self.failed && !self.pending_payload.is_empty() {
            let payload = core::mem::take(&mut self.pending_payload);
            self.dispatch(&payload, emit);
        }
    }
}

fn redact_response_secrets(mut response: LlmResponse, key: &str) -> LlmResponse {
    response.content = redact_secret(&response.content, key);
    response.reasoning = redact_secret(&response.reasoning, key);
    for tc in &mut response.tool_calls {
        tc.arguments = redact_secret(&tc.arguments, key);
        tc.id = redact_secret(&tc.id, key);
        tc.name = redact_secret(&tc.name, key);
    }
    response
}

impl LlmAdapter for OpenAiAdapter {
    fn complete(
        &mut self,
        http: &mut dyn HttpClient,
        messages: &[Message],
        tools: &[ToolSpec],
        opts: &AgentOptions,
    ) -> Result<LlmResponse, AiError> {
        self.complete_inner(http, messages, tools, opts, None)
    }

    fn complete_with_events(
        &mut self,
        http: &mut dyn HttpClient,
        messages: &[Message],
        tools: &[ToolSpec],
        opts: &AgentOptions,
        on_event: &mut dyn FnMut(LlmEvent),
    ) -> Result<LlmResponse, AiError> {
        self.complete_inner(http, messages, tools, opts, Some(on_event))
    }
}

impl OpenAiAdapter {
    fn complete_inner(
        &mut self,
        http: &mut dyn HttpClient,
        messages: &[Message],
        tools: &[ToolSpec],
        opts: &AgentOptions,
        mut on_event: Option<&mut dyn FnMut(LlmEvent)>,
    ) -> Result<LlmResponse, AiError> {
        crate::config::validate_base_url(&self.base_url)?;
        if self.api_key.is_empty() {
            return Err(AiError::Key("API key is empty".to_string()));
        }

        let mut body_map = BTreeMap::new();
        body_map.insert("model".to_string(), JsonValue::String(self.model.clone()));
        body_map.insert(
            "messages".to_string(),
            JsonValue::Array(build_openai_messages(messages)),
        );
        body_map.insert(
            "temperature".to_string(),
            JsonValue::Number(opts.temperature),
        );
        body_map.insert(
            "max_tokens".to_string(),
            JsonValue::from(opts.max_tokens as u64),
        );
        body_map.insert("stream".to_string(), JsonValue::Bool(true));
        if !tools.is_empty() {
            body_map.insert("tools".to_string(), build_openai_tools(tools));
        }

        let url = alloc::format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let req = HttpRequest {
            url,
            headers: alloc::vec![
                ("Content-Type".to_string(), "application/json".to_string()),
                (
                    "Authorization".to_string(),
                    alloc::format!("Bearer {}", self.api_key)
                ),
            ],
            body: json::to_string(&JsonValue::Object(body_map)).into_bytes(),
            timeout_ms: self.timeout_ms,
        };

        let mut raw: Vec<u8> = Vec::new();
        let mut overflow = false;
        let mut live = LiveReasoningTracker::new();
        let post_result = http.post(&req, &mut |chunk| {
            if raw.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                overflow = true;
                return false;
            }
            raw.extend_from_slice(chunk);
            if let Some(emit) = on_event.as_deref_mut() {
                live.feed(&raw, emit);
            }
            true
        });

        if overflow {
            return Err(AiError::Http(
                "HTTP response body exceeds the size limit".to_string(),
            ));
        }
        let resp = match post_result {
            Ok(r) => r,
            Err(e) => {
                return Err(AiError::Http(redact_secret(
                    &alloc::format!("network/TLS/HTTP request failed: {}", e.message()),
                    &self.api_key,
                )))
            }
        };

        if resp.error_code != 0 {
            return Err(AiError::Http(alloc::format!(
                "HTTP transport error error_code={}",
                resp.error_code
            )));
        }
        if !(200..300).contains(&resp.status) {
            let snippet_full = String::from_utf8_lossy(&raw);
            let full = alloc::format!(
                "HTTP non-2xx status: status={} {}",
                resp.status,
                snippet_full
            );
            return Err(AiError::Http(redact_and_truncate(
                &full,
                &self.api_key,
                MAX_ERROR_SNIPPET_CHARS,
            )));
        }

        let text = core::str::from_utf8(&raw)
            .map_err(|_| AiError::Http("HTTP response body is not UTF-8".to_string()))?;
        let trimmed = text.trim_start();
        let trimmed = trimmed.strip_prefix('\u{FEFF}').unwrap_or(trimmed);
        // Redact before session persistence, tool argument parsing, and answer output so a model echo can never write the key to disk.
        if trimmed.starts_with('{') {
            let response =
                redact_response_secrets(parse_non_stream(trimmed, &self.api_key)?, &self.api_key);
            if let Some(emit) = on_event.as_deref_mut() {
                if !response.reasoning.is_empty() {
                    emit(LlmEvent::ReasoningDelta(response.reasoning.clone()));
                }
            }
            Ok(response)
        } else {
            if let Some(emit) = on_event {
                live.finish(&raw, emit);
            }
            parse_sse(trimmed, &self.api_key)
                .map(|response| redact_response_secrets(response, &self.api_key))
        }
    }
}
