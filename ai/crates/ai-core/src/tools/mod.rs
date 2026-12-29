//! Tool registry and the `pre-execute -> guards -> execute -> post-execute` pipeline.

pub mod builtin;
pub mod guards;

use crate::config::Config;
use crate::json::{self, JsonValue};
use crate::platform::Platform;
use crate::types::AiError;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const MAX_TOOL_OUTPUT_BYTES: usize = 256 * 1024;
pub const READ_FILE_MAX_BYTES: usize = 64 * 1024;
pub(crate) const TOOL_OUTPUT_TRUNCATION_SUFFIX: &str =
    "\n... (tool output truncated at the 256 KiB limit)";
/// Byte budget for search results leaving room for the truncation notice so the
/// final tool output never exceeds `MAX_TOOL_OUTPUT_BYTES`.
pub(crate) const MAX_SEARCH_OUTPUT_BYTES: usize =
    MAX_TOOL_OUTPUT_BYTES - TOOL_OUTPUT_TRUNCATION_SUFFIX.len();

#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: JsonValue,
    pub is_read_only: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub proposal: Option<String>,
}

impl ToolOutput {
    pub fn ok(content: String) -> Self {
        Self {
            content,
            is_error: false,
            proposal: None,
        }
    }

    pub fn err(content: String) -> Self {
        Self {
            content,
            is_error: true,
            proposal: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolPolicy {
    pub allowed_roots: Vec<String>,
    pub deny_read_paths: Vec<String>,
    pub disabled_tools: Vec<String>,
    pub deny_commands: Vec<String>,
}

impl From<&Config> for ToolPolicy {
    fn from(c: &Config) -> Self {
        Self {
            allowed_roots: c.allowed_roots.clone(),
            deny_read_paths: c.deny_read_paths.clone(),
            disabled_tools: c.disabled_tools.clone(),
            deny_commands: c.deny_commands.clone(),
        }
    }
}

pub(crate) trait Tool {
    fn spec(&self) -> ToolSpec;
    fn guard(&self, args: &JsonValue, p: &dyn Platform, policy: &ToolPolicy)
        -> Result<(), AiError>;
    fn execute(
        &self,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError>;
}

pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub(crate) fn register(&mut self, tool: Box<dyn Tool>) {
        let name = tool.spec().name;
        if let Some(existing) = self.tools.iter_mut().find(|t| t.spec().name == name) {
            *existing = tool;
        } else {
            self.tools.push(tool);
        }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|t| t.spec()).collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tools.iter().any(|t| t.spec().name == name)
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    fn find(&self, name: &str) -> Option<&dyn Tool> {
        self.tools
            .iter()
            .find(|t| t.spec().name == name)
            .map(|b| b.as_ref())
    }

    /// Stage 1: pre-execute (existence and disabled_tools checks, argument object shape check).
    pub fn pre_execute(
        &self,
        name: &str,
        args: &JsonValue,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        if self.find(name).is_none() {
            return Err(AiError::Tool(alloc::format!(
                "unknown or unregistered tool: {}",
                name
            )));
        }
        if policy.disabled_tools.iter().any(|t| t == name) {
            return Err(AiError::Guard(alloc::format!(
                "tool {} is disabled by disabled_tools",
                name
            )));
        }
        if !matches!(args, JsonValue::Object(_)) {
            return Err(AiError::Tool(
                "tool arguments must be a JSON object".to_string(),
            ));
        }
        Ok(())
    }

    /// Stage 2: guards (command guardrail / path guardrail).
    pub fn guards(
        &self,
        name: &str,
        args: &JsonValue,
        p: &dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        match self.find(name) {
            Some(tool) => tool.guard(args, p, policy),
            None => Err(AiError::Tool(alloc::format!("unknown tool: {}", name))),
        }
    }

    /// Stage 3: execute (run the tool itself). Private method: external callers must go through `execute_pipeline` and its guards before execution.
    fn execute_inner(
        &self,
        name: &str,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        match self.find(name) {
            Some(tool) => tool.execute(args, p, policy),
            None => Err(AiError::Tool(alloc::format!("unknown tool: {}", name))),
        }
    }

    /// Stage 4: post-execute (output byte limit protection).
    pub fn post_execute(&self, mut out: ToolOutput) -> ToolOutput {
        if out.content.len() > MAX_TOOL_OUTPUT_BYTES {
            let budget = MAX_SEARCH_OUTPUT_BYTES;
            let mut end = budget;
            while end > 0 && !out.content.is_char_boundary(end) {
                end -= 1;
            }
            out.content.truncate(end);
            out.content.push_str(TOOL_OUTPUT_TRUNCATION_SUFFIX);
        }
        out
    }

    /// Full tool pipeline: pre-execute -> guards -> execute -> post-execute.
    /// Errors at any stage become a `ToolOutput` with `is_error=true` (fed back to the model or used by the Agent for decisions; never performs a write).
    pub fn execute_pipeline(
        &self,
        name: &str,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> ToolOutput {
        if let Err(e) = self.pre_execute(name, args, policy) {
            return self.post_execute(ToolOutput::err(e.message().to_string()));
        }
        if let Err(e) = self.guards(name, args, p, policy) {
            return self.post_execute(ToolOutput::err(e.message().to_string()));
        }
        match self.execute_inner(name, args, p, policy) {
            Ok(out) => self.post_execute(out),
            Err(e) => self.post_execute(ToolOutput::err(e.message().to_string())),
        }
    }
}

pub fn parse_tool_args(raw: &str) -> Result<JsonValue, AiError> {
    json::parse(raw)
        .map_err(|e| AiError::Tool(alloc::format!("failed to parse tool arguments JSON: {}", e)))
}
