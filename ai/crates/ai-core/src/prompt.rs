//! SystemPrompt section assembly (role, environment, tool rules, safety rules).

use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SystemPrompt {
    pub sections: Vec<(String, String)>,
}

impl SystemPrompt {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_section(&mut self, title: &str, body: String) {
        self.sections.push((title.to_string(), body));
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for (i, (title, body)) in self.sections.iter().enumerate() {
            if i > 0 {
                out.push_str("\n\n");
            }
            out.push_str("## ");
            out.push_str(title);
            out.push('\n');
            out.push_str(body);
        }
        out
    }
}

pub fn role_section() -> String {
    "You are the AI assistant for the EwokOS shell. Users describe their intent in natural language; you help understand directory contents, search files, and provide command proposals through the shell tool when a command needs to be executed."
        .to_string()
}

pub fn environment_section(cwd: &str, path_env: &str) -> String {
    let mut path_summary = path_env.to_string();
    if path_summary.chars().count() > 256 {
        path_summary = path_summary.chars().take(256).collect();
    }
    alloc::format!(
        "Operating system: EwokOS (user-space shell).\nCurrent working directory (cwd): {}.\nPATH summary: {}.",
        cwd,
        if path_summary.is_empty() {
            "(not set)"
        } else {
            path_summary.as_str()
        }
    )
}

pub fn tool_rules_section() -> String {
    "Tool rules:\n\
     - The shell tool only proposes single-line commands and never executes them directly; separate multiple commands with ;, do not use &&, do not include newlines, and do not use shell redirection (> or <).\n\
     - When you need to inspect file contents or search files, prefer the read-only tools read_file, grep, and glob to obtain real information before answering.\n\
     - When calling a tool, arguments must be a valid JSON object."
        .to_string()
}

pub fn safety_section() -> String {
    "Safety rules:\n\
     - The AI only proposes commands and never executes them automatically; every command must be confirmed by the user with [y/N] before the shell executes it, so remind the user of confirmation responsibility.\n\
     - Write and edit file tools are disabled; read-only tools are restricted by allowed_roots directory-segment boundaries and deny_read_paths.\n\
     - Do not read or leak sensitive paths such as the API key, session files, or audit files; dangerous commands listed in deny_commands will be rejected by the guardrail.\n\
     - Prioritize safety and the smallest blast radius; when uncertain, only explain and do not propose high-risk commands."
        .to_string()
}
