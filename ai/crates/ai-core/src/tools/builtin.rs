//! Built-in tools: `shell` (proposal only), `read_file`, `grep`, `glob`. All are read-only or only produce proposals.

use super::guards::{check_read_path, check_shell_command, is_path_allowed_with_cwd};
use super::{Tool, ToolOutput, ToolPolicy, ToolSpec, READ_FILE_MAX_BYTES};
use crate::json::JsonValue;
use crate::pathutil::{join_path, normalize_path};
use crate::platform::Platform;
use crate::types::AiError;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

const MAX_SEARCH_DEPTH: usize = 8;
const MAX_SEARCH_FILES: usize = 500;
const MAX_SEARCH_BYTES: usize = crate::tools::MAX_SEARCH_OUTPUT_BYTES;
const PER_FILE_SCAN_BYTES: usize = 512 * 1024;
const MAX_PATTERN_BYTES: usize = 512;

fn string_arg<'a>(args: &'a JsonValue, key: &str) -> Result<&'a str, AiError> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| AiError::Tool(alloc::format!("missing string argument {}", key)))
}

fn is_dir(p: &dyn Platform, path: &str) -> bool {
    p.list_dir(path).is_ok()
}

fn exists(p: &dyn Platform, path: &str) -> bool {
    p.file_mode(path).is_ok()
}

// ---------------- shell (proposal only, never executed) ----------------

pub struct ShellTool;

impl Tool for ShellTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "shell".to_string(),
            description:
                "Propose a single-line command to execute in the EwokOS shell (returns a proposal only; not executed; requires user confirmation). Separate multiple commands with ;, and do not use && or newlines."
                    .to_string(),
            parameters: JsonValue::object(alloc::vec![
                ("type", "object".into()),
                (
                    "properties",
                    JsonValue::object(alloc::vec![(
                        "command",
                        JsonValue::object(alloc::vec![
                            ("type", "string".into()),
                            ("description", "Single-line shell command; separate multiple steps with ;".into()),
                        ]),
                    )]),
                ),
                (
                    "required",
                    JsonValue::Array(alloc::vec!["command".into()]),
                ),
            ]),
            is_read_only: false,
        }
    }

    fn guard(
        &self,
        args: &JsonValue,
        _p: &dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        let cmd = string_arg(args, "command")?;
        check_shell_command(cmd, &policy.deny_commands, &policy.disabled_tools)
    }

    fn execute(
        &self,
        args: &JsonValue,
        _p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        let cmd = string_arg(args, "command")?.trim().to_string();
        // Self-check the guardrail inside execute (consistent with read-only tools rechecking the path guardrail in execute) to prevent bypassing the guard stage and executing a proposal directly
        check_shell_command(&cmd, &policy.deny_commands, &policy.disabled_tools)?;
        Ok(ToolOutput {
            content: alloc::format!(
                "Command proposal generated (not executed; requires user confirmation): {}",
                cmd
            ),
            is_error: false,
            proposal: Some(cmd),
        })
    }
}

// ---------------- read_file ----------------

pub struct ReadFileTool;

impl Tool for ReadFileTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read_file".to_string(),
            description: "Read text file contents within allowed directories (64 KiB limit; protected paths are rejected)".to_string(),
            parameters: JsonValue::object(alloc::vec![
                ("type", "object".into()),
                (
                    "properties",
                    JsonValue::object(alloc::vec![(
                        "path",
                        JsonValue::object(alloc::vec![("type", "string".into())]),
                    )]),
                ),
                ("required", JsonValue::Array(alloc::vec!["path".into()])),
            ]),
            is_read_only: true,
        }
    }

    fn guard(
        &self,
        args: &JsonValue,
        p: &dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        let raw = string_arg(args, "path")?;
        check_read_path(raw, p, &policy.allowed_roots, &policy.deny_read_paths)?;
        Ok(())
    }

    fn execute(
        &self,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        let raw = string_arg(args, "path")?;
        let abs = check_read_path(raw, p, &policy.allowed_roots, &policy.deny_read_paths)?;
        if is_dir(p, &abs) {
            return Ok(ToolOutput::err(alloc::format!(
                "target is a directory, not a file: {}",
                abs
            )));
        }
        // Pass limit + 1 to detect oversized files (whether the platform read_file errors or truncates when over the limit)
        match p.read_file(&abs, READ_FILE_MAX_BYTES + 1) {
            Ok(data) => {
                if data.len() > READ_FILE_MAX_BYTES {
                    return Ok(ToolOutput::err(
                        "file size exceeds the 64 KiB (65536 bytes) read limit; rejected"
                            .to_string(),
                    ));
                }
                Ok(ToolOutput::ok(String::from_utf8_lossy(&data).into_owned()))
            }
            Err(e) => Ok(ToolOutput::err(alloc::format!(
                "failed to read file (or exceeds the 64 KiB limit): {}",
                e.message()
            ))),
        }
    }
}

// ---------------- grep ----------------

pub struct GrepTool;

impl Tool for GrepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".to_string(),
            description: "Search file contents by literal substring within allowed directories (depth<=8, files<=500, output<=256 KiB)".to_string(),
            parameters: JsonValue::object(alloc::vec![
                ("type", "object".into()),
                (
                    "properties",
                    JsonValue::object(alloc::vec![
                        ("pattern", JsonValue::object(alloc::vec![("type", "string".into())])),
                        ("path", JsonValue::object(alloc::vec![("type", "string".into())])),
                    ]),
                ),
                ("required", JsonValue::Array(alloc::vec!["pattern".into()])),
            ]),
            is_read_only: true,
        }
    }

    fn guard(
        &self,
        args: &JsonValue,
        p: &dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        let pattern = string_arg(args, "pattern")?;
        if pattern.is_empty() || pattern.len() > MAX_PATTERN_BYTES {
            return Err(AiError::Tool(
                "grep pattern is empty or too long".to_string(),
            ));
        }
        let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        check_read_path(raw_path, p, &policy.allowed_roots, &policy.deny_read_paths)?;
        Ok(())
    }

    fn execute(
        &self,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        let pattern = string_arg(args, "pattern")?;
        let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let cwd = p.getcwd().unwrap_or_else(|_| "/".to_string());
        let root = check_read_path(raw_path, p, &policy.allowed_roots, &policy.deny_read_paths)?;

        let roots = &policy.allowed_roots;
        let denies = &policy.deny_read_paths;
        let entry_ok =
            |path: &str| -> bool { is_path_allowed_with_cwd(path, &cwd, roots, denies, true) };

        let mut out = String::new();
        let mut truncated = false;
        let mut files_scanned = 0usize;
        let mut dirs_visited = 0usize;

        // Explicit stack: (path, directory recursion depth, is_directory)
        let mut stack: Vec<(String, usize, bool)> = Vec::new();
        if is_dir(&*p, &root) {
            stack.push((root.clone(), 0, true));
        } else if exists(&*p, &root) {
            stack.push((root.clone(), 0, false));
        }

        'outer: while let Some((path, depth, is_directory)) = stack.pop() {
            if !entry_ok(&path) {
                continue;
            }
            if is_directory {
                if depth > MAX_SEARCH_DEPTH || dirs_visited >= MAX_SEARCH_FILES {
                    continue;
                }
                dirs_visited += 1;
                let mut entries = match p.list_dir(&path) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                entries.sort();
                // Push in reverse order so popping yields ascending order (stable results)
                for name in entries.into_iter().rev() {
                    if name == "." || name == ".." || name.is_empty() {
                        continue;
                    }
                    let child = if name.contains('/') {
                        normalize_path(&alloc::format!("{}/{}", path, name), "/")
                    } else {
                        join_path(&path, &name)
                    };
                    if !entry_ok(&child) {
                        continue;
                    }
                    if is_dir(&*p, &child) {
                        if depth < MAX_SEARCH_DEPTH {
                            stack.push((child, depth + 1, true));
                        }
                    } else if exists(&*p, &child) {
                        stack.push((child, depth + 1, false));
                    }
                }
            } else {
                if files_scanned >= MAX_SEARCH_FILES {
                    truncated = true;
                    break 'outer;
                }
                files_scanned += 1;
                let data = match p.read_file(&path, PER_FILE_SCAN_BYTES + 1) {
                    Ok(d) => d,
                    Err(_) => continue,
                };
                let limit = core::cmp::min(data.len(), PER_FILE_SCAN_BYTES);
                let text = String::from_utf8_lossy(&data[..limit]);
                for (idx, line) in text.lines().enumerate() {
                    if line.contains(pattern) {
                        let row = alloc::format!("{}:{}: {}\n", path, idx + 1, line);
                        if out.len() + row.len() > MAX_SEARCH_BYTES {
                            truncated = true;
                            break 'outer;
                        }
                        out.push_str(&row);
                    }
                }
            }
        }

        if out.is_empty() && !truncated {
            out.push_str("(no matching content found)");
        } else if truncated {
            out.push_str("... (results truncated at the depth/count/byte limit)\n");
        }
        Ok(ToolOutput::ok(out))
    }
}

// ---------------- glob ----------------

pub struct GlobTool;

struct GlobState {
    out: String,
    matched: usize,
    truncated: bool,
}

impl GlobState {
    fn add(&mut self, path: &str) {
        if self.matched >= MAX_SEARCH_FILES {
            self.truncated = true;
            return;
        }
        let line = alloc::format!("{}\n", path);
        if self.out.len() + line.len() > MAX_SEARCH_BYTES {
            self.truncated = true;
            return;
        }
        self.out.push_str(&line);
        self.matched += 1;
    }
}

/// Segment matching supporting `*` (any characters within a segment) and `?` (single character), without recursive backtracking blowup.
pub fn match_glob_segment(pat: &str, name: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let s: Vec<char> = name.chars().collect();
    let (mut i, mut j) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (usize::MAX, 0usize);
    while j < s.len() {
        if i < p.len() && (p[i] == '?' || p[i] == s[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star_p = i;
            star_s = j;
            i += 1;
        } else if star_p != usize::MAX {
            i = star_p + 1;
            star_s += 1;
            j = star_s;
        } else {
            return false;
        }
    }
    while i < p.len() && p[i] == '*' {
        i += 1;
    }
    i == p.len()
}

#[allow(clippy::too_many_arguments)]
fn glob_walk(
    p: &dyn Platform,
    dir: &str,
    segs: &[&str],
    idx: usize,
    depth: usize,
    cwd: &str,
    policy: &ToolPolicy,
    state: &mut GlobState,
) {
    if state.truncated || depth > MAX_SEARCH_DEPTH || segs.len() > 32 {
        return;
    }
    if idx == segs.len() {
        if is_path_allowed_with_cwd(
            dir,
            cwd,
            &policy.allowed_roots,
            &policy.deny_read_paths,
            true,
        ) {
            state.add(dir);
        }
        return;
    }

    let seg = segs[idx];
    if seg == "**" {
        if idx + 1 == segs.len() {
            // Trailing **: enumerate all descendant entries
            let mut stack: Vec<(String, usize)> = alloc::vec![(dir.to_string(), depth)];
            while let Some((d, dep)) = stack.pop() {
                if state.truncated || dep > MAX_SEARCH_DEPTH {
                    continue;
                }
                let entries = match p.list_dir(&d) {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                for name in entries {
                    if name == "." || name == ".." || name.is_empty() {
                        continue;
                    }
                    let child = join_path(&d, &name);
                    if !is_path_allowed_with_cwd(
                        &child,
                        cwd,
                        &policy.allowed_roots,
                        &policy.deny_read_paths,
                        true,
                    ) {
                        continue;
                    }
                    state.add(&child);
                    if is_dir(p, &child) {
                        stack.push((child, dep + 1));
                    }
                }
            }
            return;
        }
        // Zero-level match
        glob_walk(p, dir, segs, idx + 1, depth, cwd, policy, state);
        // Multi-level directory match
        if depth < MAX_SEARCH_DEPTH && !state.truncated {
            if let Ok(mut entries) = p.list_dir(dir) {
                entries.sort();
                for name in entries {
                    let child = join_path(dir, &name);
                    if !is_path_allowed_with_cwd(
                        &child,
                        cwd,
                        &policy.allowed_roots,
                        &policy.deny_read_paths,
                        true,
                    ) {
                        continue;
                    }
                    if is_dir(p, &child) {
                        glob_walk(p, &child, segs, idx, depth + 1, cwd, policy, state);
                    }
                }
            }
        }
        return;
    }

    if seg == "." {
        glob_walk(p, dir, segs, idx + 1, depth, cwd, policy, state);
        return;
    }

    let entries = match p.list_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for name in entries {
        if state.truncated {
            break;
        }
        if name == "." || name == ".." || name.is_empty() {
            continue;
        }
        if !match_glob_segment(seg, &name) {
            continue;
        }
        let child = join_path(dir, &name);
        if !is_path_allowed_with_cwd(
            &child,
            cwd,
            &policy.allowed_roots,
            &policy.deny_read_paths,
            true,
        ) {
            continue;
        }
        if idx + 1 == segs.len() {
            state.add(&child);
        } else if depth < MAX_SEARCH_DEPTH && is_dir(p, &child) {
            glob_walk(p, &child, segs, idx + 1, depth + 1, cwd, policy, state);
        }
    }
}

impl Tool for GlobTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob".to_string(),
            description:
                "Find file paths by glob pattern within allowed directories (supports *, **, ?; depth<=8, count<=500, output<=256 KiB)"
                    .to_string(),
            parameters: JsonValue::object(alloc::vec![
                ("type", "object".into()),
                (
                    "properties",
                    JsonValue::object(alloc::vec![
                        ("pattern", JsonValue::object(alloc::vec![("type", "string".into())])),
                        ("path", JsonValue::object(alloc::vec![("type", "string".into())])),
                    ]),
                ),
                ("required", JsonValue::Array(alloc::vec!["pattern".into()])),
            ]),
            is_read_only: true,
        }
    }

    fn guard(
        &self,
        args: &JsonValue,
        p: &dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        let pattern = string_arg(args, "pattern")?;
        if pattern.is_empty() || pattern.len() > MAX_PATTERN_BYTES {
            return Err(AiError::Tool(
                "glob pattern is empty or too long".to_string(),
            ));
        }
        let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        check_read_path(raw_path, p, &policy.allowed_roots, &policy.deny_read_paths)?;
        Ok(())
    }

    fn execute(
        &self,
        args: &JsonValue,
        p: &mut dyn Platform,
        policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        let pattern = string_arg(args, "pattern")?;
        let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let cwd = p.getcwd().unwrap_or_else(|_| "/".to_string());
        let base = check_read_path(raw_path, p, &policy.allowed_roots, &policy.deny_read_paths)?;

        let segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
        let mut state = GlobState {
            out: String::new(),
            matched: 0,
            truncated: false,
        };
        if !segs.is_empty() {
            glob_walk(p, &base, &segs, 0, 0, &cwd, policy, &mut state);
        }
        if state.out.is_empty() {
            state.out = "(no matching paths)".to_string();
        } else if state.truncated {
            state
                .out
                .push_str("... (results truncated at the count/byte/depth limit)\n");
        }
        Ok(ToolOutput::ok(state.out))
    }
}
