//! Core data types and unified error type.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// Unified error type. `Http` maps to CLI exit code 3; all others map to exit code 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiError {
    /// Invalid command-line argument, session ID, mode, etc.
    InvalidArg(String),
    /// Config file parsing or config value error.
    Config(String),
    /// API key missing, empty, or file permissions do not satisfy `mode & 077 == 0`.
    Key(String),
    /// Invalid session ID or session does not exist.
    Session(String),
    /// JSON parse/serialization error.
    Json(String),
    /// Platform file or standard stream I/O error.
    Io(String),
    /// Rejected by a safety guardrail (shell command guardrail, path guardrail, disabled tool, etc.).
    Guard(String),
    /// Tool execution error.
    Tool(String),
    /// Network, TLS, DNS, timeout, or upstream API protocol/status error (does not carry the API key).
    Http(String),
}

impl AiError {
    /// Map to CLI exit code: `Http` -> 3, all others -> 2.
    pub fn exit_code(&self) -> i32 {
        match self {
            AiError::Http(_) => 3,
            _ => 2,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            AiError::InvalidArg(s)
            | AiError::Config(s)
            | AiError::Key(s)
            | AiError::Session(s)
            | AiError::Json(s)
            | AiError::Io(s)
            | AiError::Guard(s)
            | AiError::Tool(s)
            | AiError::Http(s) => s.as_str(),
        }
    }
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tag = match self {
            AiError::InvalidArg(_) => "invalid-arg",
            AiError::Config(_) => "config",
            AiError::Key(_) => "key",
            AiError::Session(_) => "session",
            AiError::Json(_) => "json",
            AiError::Io(_) => "io",
            AiError::Guard(_) => "guard",
            AiError::Tool(_) => "tool",
            AiError::Http(_) => "http",
        };
        write!(f, "{}: {}", tag, self.message())
    }
}

/// Message role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Tool call request initiated by the LLM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Arguments as a raw JSON string.
    pub arguments: String,
}

/// Message content block.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentBlock {
    Text(String),
    Reasoning(String),
    ToolCall(ToolCall),
    ToolResult {
        tool_call_id: String,
        name: String,
        content: String,
        is_error: bool,
    },
}

/// Conversation message (shared by session projection and LLM requests).
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn system_msg(text: &str) -> Self {
        Self {
            role: Role::System,
            content: alloc::vec![ContentBlock::Text(text.to_string())],
        }
    }

    pub fn user(text: &str) -> Self {
        Self {
            role: Role::User,
            content: alloc::vec![ContentBlock::Text(text.to_string())],
        }
    }

    pub fn text_content(&self) -> String {
        let mut out = String::new();
        for b in &self.content {
            if let ContentBlock::Text(t) = b {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        out
    }
}

/// Streaming output delta chunk.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamChunk {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: Option<String>,
    },
    Done,
}

/// Parameters for a single AgentLoop run.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentOptions {
    pub max_steps: usize,
    pub max_tokens: u32,
    pub temperature: f64,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            max_steps: 4,
            max_tokens: 512,
            temperature: 0.0,
        }
    }
}
