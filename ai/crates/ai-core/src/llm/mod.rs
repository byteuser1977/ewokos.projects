//! LLM Adapter seam: OpenAI Chat Completions and a scriptable `mock` provider.

pub mod openai;

use crate::http::HttpClient;
use crate::json;
use crate::tools::ToolSpec;
use crate::types::{AgentOptions, AiError, Message, Role, ToolCall};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq)]
pub struct LlmResponse {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub stop_reason: String,
}

/// Incremental model output events emitted during a streaming completion request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlmEvent {
    /// A fragment of model-provided `reasoning_content` received from an SSE event.
    ReasoningDelta(String),
}

pub trait LlmAdapter {
    fn complete(
        &mut self,
        http: &mut dyn HttpClient,
        messages: &[Message],
        tools: &[ToolSpec],
        opts: &AgentOptions,
    ) -> Result<LlmResponse, AiError>;

    /// Complete a request while reporting reasoning deltas; adapters without live streaming report the completed reasoning once.
    fn complete_with_events(
        &mut self,
        http: &mut dyn HttpClient,
        messages: &[Message],
        tools: &[ToolSpec],
        opts: &AgentOptions,
        on_event: &mut dyn FnMut(LlmEvent),
    ) -> Result<LlmResponse, AiError> {
        let response = self.complete(http, messages, tools, opts)?;
        if !response.reasoning.is_empty() {
            on_event(LlmEvent::ReasoningDelta(response.reasoning.clone()));
        }
        Ok(response)
    }
}

/// Replace sensitive substrings in a string with `***` (prevents error messages from leaking the key).
pub fn redact_secret(text: &str, secret: &str) -> String {
    if secret.is_empty() {
        text.to_string()
    } else {
        text.replace(secret, "***")
    }
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(n.len())
        .any(|w| w.eq_ignore_ascii_case(n))
}

fn make_shell_call(id: &str, cmd: &str) -> ToolCall {
    let args = json::to_string(&json::JsonValue::object(alloc::vec![(
        "command",
        cmd.into(),
    )]));
    ToolCall {
        id: id.to_string(),
        name: "shell".to_string(),
        arguments: args,
    }
}

/// Scriptable mock provider: bypasses `HttpClient` and never reads the key file.
pub struct MockAdapter {
    pub script: alloc::vec::Vec<crate::config::MockStep>,
    pub cursor: usize,
}

impl MockAdapter {
    pub fn new(
        script: alloc::vec::Vec<crate::config::MockStep>,
        initial_cursor: usize,
    ) -> Self {
        Self {
            script,
            cursor: initial_cursor,
        }
    }
}

impl LlmAdapter for MockAdapter {
    fn complete(
        &mut self,
        _http: &mut dyn HttpClient,
        messages: &[Message],
        _tools: &[ToolSpec],
        _opts: &AgentOptions,
    ) -> Result<LlmResponse, AiError> {
        if !self.script.is_empty() {
            let idx = self.cursor % self.script.len();
            let step = self.script[idx].clone();
            self.cursor += 1;
            match step {
                crate::config::MockStep::Command(cmd) => {
                    let id = alloc::format!("mock_call_{}", self.cursor);
                    return Ok(LlmResponse {
                        content: alloc::format!("Suggested command: {}", cmd),
                        reasoning: String::new(),
                        tool_calls: alloc::vec![make_shell_call(&id, &cmd)],
                        stop_reason: "tool_calls".to_string(),
                    });
                }
                crate::config::MockStep::Text(text) => {
                    return Ok(LlmResponse {
                        content: text,
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                        stop_reason: "stop".to_string(),
                    });
                }
            }
        }

        let last_user = messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map(|m| m.text_content())
            .unwrap_or_default();

        // Keep the plan-mandated Chinese keyword as Unicode escapes so the
        // source stays ASCII-only while runtime behavior is unchanged.
        const LIST_TRIGGER_CJK: &str = "\u{5217}\u{51fa}";
        if contains_ascii_case_insensitive(&last_user, "list")
            || last_user.contains(LIST_TRIGGER_CJK)
        {
            return Ok(LlmResponse {
                content: "Suggested command: ls".to_string(),
                reasoning: String::new(),
                tool_calls: alloc::vec![make_shell_call("mock_call_ls", "ls")],
                stop_reason: "tool_calls".to_string(),
            });
        }

        Ok(LlmResponse {
            content: "MOCK_OK".to_string(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            stop_reason: "stop".to_string(),
        })
    }
}
