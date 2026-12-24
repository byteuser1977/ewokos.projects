//! Append-only JSONL session storage (§4.2).
//!
//! - On open, automatically truncate an incomplete trailing line (no newline or invalid JSON) and persist the repair;
//! - A single session is capped at 256 KiB; when exceeded, trim from the oldest events down to <=192 KiB (keeping the newest events);
//! - `derive_messages()` projects events into the model message sequence with identical results before and after reopening.

use crate::json::{self, JsonValue};
use crate::pathutil::{is_valid_session_id, join_path};
use crate::platform::Platform;
use crate::types::{AiError, ContentBlock, Message, Role, ToolCall};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const SESSION_MAX_BYTES: usize = 256 * 1024;
pub const SESSION_TRIM_TARGET_BYTES: usize = 192 * 1024;
const MAX_SESSION_READ_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum SessionEvent {
    User {
        ts: u64,
        text: String,
    },
    Assistant {
        ts: u64,
        content: String,
        reasoning: String,
        tool_calls: Vec<ToolCall>,
    },
    ToolResult {
        ts: u64,
        tool_call_id: String,
        name: String,
        content: String,
        is_error: bool,
    },
}

fn tool_call_to_json(tc: &ToolCall) -> JsonValue {
    JsonValue::object(alloc::vec![
        ("id", tc.id.clone().into()),
        ("name", tc.name.clone().into()),
        ("arguments", tc.arguments.clone().into()),
    ])
}

fn tool_call_from_json(v: &JsonValue) -> Option<ToolCall> {
    Some(ToolCall {
        id: v.get("id")?.as_str()?.to_string(),
        name: v.get("name")?.as_str()?.to_string(),
        arguments: v.get("arguments")?.as_str()?.to_string(),
    })
}

impl SessionEvent {
    pub fn ts(&self) -> u64 {
        match self {
            SessionEvent::User { ts, .. }
            | SessionEvent::Assistant { ts, .. }
            | SessionEvent::ToolResult { ts, .. } => *ts,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        match self {
            SessionEvent::User { ts, text } => JsonValue::object(alloc::vec![
                ("type", "user".into()),
                ("ts", (*ts).into()),
                ("text", text.clone().into()),
            ]),
            SessionEvent::Assistant {
                ts,
                content,
                reasoning,
                tool_calls,
            } => JsonValue::object(alloc::vec![
                ("type", "assistant".into()),
                ("ts", (*ts).into()),
                ("content", content.clone().into()),
                ("reasoning", reasoning.clone().into()),
                (
                    "tool_calls",
                    JsonValue::Array(tool_calls.iter().map(tool_call_to_json).collect()),
                ),
            ]),
            SessionEvent::ToolResult {
                ts,
                tool_call_id,
                name,
                content,
                is_error,
            } => JsonValue::object(alloc::vec![
                ("type", "tool_result".into()),
                ("ts", (*ts).into()),
                ("tool_call_id", tool_call_id.clone().into()),
                ("name", name.clone().into()),
                ("content", content.clone().into()),
                ("is_error", (*is_error).into()),
            ]),
        }
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        match v.get("type")?.as_str()? {
            "user" => Some(SessionEvent::User {
                ts: v.get("ts")?.as_u64()?,
                text: v.get("text")?.as_str()?.to_string(),
            }),
            "assistant" => {
                let mut tool_calls = Vec::new();
                for tc in v.get("tool_calls")?.as_array()? {
                    tool_calls.push(tool_call_from_json(tc)?);
                }
                Some(SessionEvent::Assistant {
                    ts: v.get("ts")?.as_u64()?,
                    content: v.get("content")?.as_str()?.to_string(),
                    reasoning: v
                        .get("reasoning")
                        .and_then(|r| r.as_str())
                        .unwrap_or("")
                        .to_string(),
                    tool_calls,
                })
            }
            "tool_result" => Some(SessionEvent::ToolResult {
                ts: v.get("ts")?.as_u64()?,
                tool_call_id: v.get("tool_call_id")?.as_str()?.to_string(),
                name: v.get("name")?.as_str()?.to_string(),
                content: v.get("content")?.as_str()?.to_string(),
                is_error: v.get("is_error")?.as_bool()?,
            }),
            _ => None,
        }
    }

    pub fn to_jsonl_line(&self) -> String {
        let mut s = json::to_string(&self.to_json());
        s.push('\n');
        s
    }

    fn from_jsonl_line(bytes: &[u8]) -> Result<Self, ()> {
        let text = core::str::from_utf8(bytes).map_err(|_| ())?;
        let v = json::parse(text).map_err(|_| ())?;
        Self::from_json(&v).ok_or(())
    }
}

/// Project an event sequence into model messages (`ToolResult` corresponds one-to-one with `tool_calls`).
pub fn derive_messages(events: &[SessionEvent]) -> Vec<Message> {
    let mut out = Vec::new();
    for ev in events {
        match ev {
            SessionEvent::User { text, .. } => out.push(Message::user(text)),
            SessionEvent::Assistant {
                content,
                tool_calls,
                ..
            } => {
                let mut blocks = Vec::new();
                if !content.is_empty() {
                    blocks.push(ContentBlock::Text(content.clone()));
                }
                for tc in tool_calls {
                    blocks.push(ContentBlock::ToolCall(tc.clone()));
                }
                out.push(Message {
                    role: Role::Assistant,
                    content: blocks,
                });
            }
            SessionEvent::ToolResult {
                tool_call_id,
                name,
                content,
                is_error,
                ..
            } => out.push(Message {
                role: Role::Tool,
                content: alloc::vec![ContentBlock::ToolResult {
                    tool_call_id: tool_call_id.clone(),
                    name: name.clone(),
                    content: content.clone(),
                    is_error: *is_error,
                }],
            }),
        }
    }
    out
}

pub struct Session {
    pub id: String,
    pub dir: String,
    pub path: String,
    pub events: Vec<SessionEvent>,
    bytes: usize,
    pub repaired_on_open: bool,
    pub trimmed_on_open: bool,
}

impl Session {
    pub fn open(
        p: &mut dyn Platform,
        session_dir: &str,
        id: &str,
    ) -> Result<Self, AiError> {
        if !is_valid_session_id(id) {
            return Err(AiError::Session(alloc::format!("invalid session ID: {}", id)));
        }
        p.mkdirs_0700(session_dir).map_err(|e| {
            AiError::Session(alloc::format!("failed to create session directory: {}", e.message()))
        })?;
        let path = join_path(session_dir, &alloc::format!("{}.jsonl", id));

        let mut sess = Session {
            id: id.to_string(),
            dir: session_dir.to_string(),
            path: path.clone(),
            events: Vec::new(),
            bytes: 0,
            repaired_on_open: false,
            trimmed_on_open: false,
        };

        if p.file_mode(&path).is_ok() {
            let raw = p.read_file(&path, MAX_SESSION_READ_BYTES).map_err(|e| {
                AiError::Session(alloc::format!("failed to read session file: {}", e.message()))
            })?;
            let mut offset = 0usize;
            let mut valid_end = 0usize;
            while offset < raw.len() {
                match raw[offset..].iter().position(|b| *b == b'\n') {
                    Some(rel) => {
                        let line_end = offset + rel;
                        let next_offset = line_end + 1;
                        let mut line = &raw[offset..line_end];
                        if line.last() == Some(&b'\r') {
                            line = &line[..line.len() - 1];
                        }
                        if line.iter().all(|b| b.is_ascii_whitespace()) {
                            valid_end = next_offset;
                            offset = next_offset;
                            continue;
                        }
                        match SessionEvent::from_jsonl_line(line) {
                            Ok(ev) => {
                                sess.events.push(ev);
                                valid_end = next_offset;
                                offset = next_offset;
                            }
                            Err(()) => {
                                // Corrupted line: truncate at the last valid newline
                                break;
                            }
                        }
                    }
                    None => {
                        // No trailing newline: incomplete final line
                        break;
                    }
                }
            }
            sess.repaired_on_open = valid_end != raw.len();
            let trimmed = sess.enforce_size_limit_in_memory();
            if trimmed {
                sess.trimmed_on_open = true;
            }
            if sess.repaired_on_open || trimmed {
                let content = sess.serialize_all();
                p.write_file_0600(&path, content.as_bytes()).map_err(|e| {
                    AiError::Session(alloc::format!("failed to persist session repair/trim: {}", e.message()))
                })?;
                sess.bytes = content.len();
            } else {
                sess.bytes = sess.serialize_all().len();
            }
        } else {
            // Create a new empty session file to ensure 0600 permissions
            p.append_file_0600(&path, b"").map_err(|e| {
                AiError::Session(alloc::format!("failed to create session file: {}", e.message()))
            })?;
        }

        Ok(sess)
    }

    fn serialize_all(&self) -> String {
        let mut out = String::with_capacity(self.bytes);
        for ev in &self.events {
            out.push_str(&ev.to_jsonl_line());
        }
        out
    }

    fn enforce_size_limit_in_memory(&mut self) -> bool {
        fn event_len(ev: &SessionEvent) -> usize {
            ev.to_jsonl_line().len()
        }

        let mut total: usize = self.events.iter().map(event_len).sum();
        if total <= SESSION_MAX_BYTES {
            return false;
        }
        let mut drop_front = 0usize;
        // Boundary: keep at least the last 1 event; if a single event itself is > 192 KiB, "keep the latest event" and <=192 KiB cannot both hold
        while total > SESSION_TRIM_TARGET_BYTES && drop_front + 1 < self.events.len() {
            total -= event_len(&self.events[drop_front]);
            drop_front += 1;
        }
        // After dropping the prefix, if the new first event is an adjacent ToolResult (whose parent Assistant(tool_calls) was trimmed),
        // skip these orphan ToolResults too; kept_bytes below recomputes the exact byte count from the actually retained events
        while drop_front < self.events.len()
            && matches!(self.events[drop_front], SessionEvent::ToolResult { .. })
        {
            drop_front += 1;
        }
        if drop_front > 0 {
            self.events.drain(0..drop_front);
        }

        // Defensive global cleanup: ensure every ToolResult's tool_call_id in the retained sequence appeared in an earlier Assistant's tool_calls
        let mut seen_call_ids = alloc::collections::BTreeSet::new();
        let mut kept: Vec<SessionEvent> = Vec::with_capacity(self.events.len());
        let mut kept_bytes = 0usize;
        for ev in self.events.drain(..) {
            let keep_ev = match &ev {
                SessionEvent::Assistant { tool_calls, .. } => {
                    for tc in tool_calls {
                        seen_call_ids.insert(tc.id.clone());
                    }
                    true
                }
                SessionEvent::ToolResult { tool_call_id, .. } => {
                    seen_call_ids.contains(tool_call_id)
                }
                SessionEvent::User { .. } => true,
            };
            if keep_ev {
                kept_bytes += event_len(&ev);
                kept.push(ev);
            }
        }
        self.events = kept;
        self.bytes = kept_bytes;
        true
    }

    pub fn append(&mut self, p: &mut dyn Platform, ev: SessionEvent) -> Result<(), AiError> {
        let line = ev.to_jsonl_line();
        self.events.push(ev);
        self.bytes += line.len();

        let mut write_err = None;
        if let Err(e) = p.append_file_0600(&self.path, line.as_bytes()) {
            write_err = Some(AiError::Io(alloc::format!("failed to append to session: {}", e.message())));
        }

        if self.bytes > SESSION_MAX_BYTES {
            self.enforce_size_limit_in_memory();
            let content = self.serialize_all();
            self.bytes = content.len();
            p.write_file_0600(&self.path, content.as_bytes()).map_err(|e| {
                AiError::Io(alloc::format!("failed to rewrite trimmed session: {}", e.message()))
            })?;
            return Ok(());
        }

        match write_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub fn derive_messages(&self) -> Vec<Message> {
        derive_messages(&self.events)
    }

    pub fn assistant_event_count(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, SessionEvent::Assistant { .. }))
            .count()
    }
}
