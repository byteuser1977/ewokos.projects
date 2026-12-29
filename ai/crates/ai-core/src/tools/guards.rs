//! Tool guardrails: the `shell` command guardrail and the read-only path guardrail (§5.1).

use crate::config::DEFAULT_DENY_COMMANDS;
use crate::pathutil::{normalize_path, path_is_within};
use crate::platform::Platform;
use crate::types::AiError;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const MAX_SHELL_CMD_BYTES: usize = 1024;

pub fn default_deny_commands() -> Vec<String> {
    DEFAULT_DENY_COMMANDS
        .iter()
        .map(|s| s.to_string())
        .collect()
}

/// Determine whether a token is a leading environment variable assignment (e.g. `FOO=1`).
fn is_env_assignment(tok: &str) -> bool {
    let mut parts = tok.splitn(2, '=');
    let name = parts.next().unwrap_or("");
    let has_eq = parts.next().is_some();
    has_eq
        && !name.is_empty()
        && (name.as_bytes()[0] == b'_' || name.as_bytes()[0].is_ascii_alphabetic())
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn basename_of(token: &str) -> &str {
    match token.rfind('/') {
        Some(pos) => &token[pos + 1..],
        None => token,
    }
}

/// Split into subcommand segments at unquoted `;` (byte-for-byte aligned with shell.c find_unquoted_semicolon
/// and ai_bridge.c find_unquoted_semi_bridge: ONLY `"` toggles quoting; backslash and `'` are not special here).
/// All original characters are preserved so downstream pipe splitting and cmain argv parsing match shell.c.
fn split_unquoted_segments(cmd: &str) -> Vec<String> {
    let mut segs = Vec::new();
    let mut cur = String::new();
    let mut in_double = false;

    for c in cmd.chars() {
        if c == '"' {
            in_double = !in_double;
            cur.push(c);
        } else if !in_double && c == ';' {
            segs.push(core::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    segs.push(cur);
    segs
}

/// C `is_blank_str` semantics (space, tab, CR, LF only); avoids Rust Unicode `trim()` divergence from ai_bridge.c.
fn is_c_blank(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

/// Aligned with shell.c find_unquoted_pipe: only `"` toggles in_q (does not handle `\` escapes or single quotes `'`), splitting out all pipe stages.
fn split_pipe_stages(seg: &str) -> Vec<&str> {
    let mut stages = Vec::new();
    let mut in_q = false;
    let mut start = 0usize;
    for (i, b) in seg.bytes().enumerate() {
        if b == b'"' {
            in_q = !in_q;
        } else if !in_q && b == b'|' {
            stages.push(&seg[start..i]);
            start = i + 1;
        }
    }
    stages.push(&seg[start..]);
    stages
}

/// Aligned with shell.c do_stage_cmd redirection truncation: only `"` toggles in_q; truncate at the first `>` or `<` when !in_q and take the prefix.
fn truncate_redirection(stage: &str) -> &str {
    let mut in_q = false;
    for (i, b) in stage.bytes().enumerate() {
        if b == b'"' {
            in_q = !in_q;
        } else if !in_q && (b == b'>' || b == b'<') {
            return &stage[..i];
        }
    }
    stage
}

/// Faithfully reproduces cmain.c read_cmain_arg: only `"` toggles quoted (not written), `\` escapes the next byte,
/// unquoted `' '`/`'\t'`/`'\n'` terminate a token, and at most ARG_MAX=64 argv entries are collected.
fn parse_cmain_args(s: &str) -> Vec<String> {
    const ARG_MAX: usize = 64;
    let b = s.as_bytes();
    let n = b.len();
    let mut pos = 0usize;
    let mut args: Vec<String> = Vec::new();

    while args.len() < ARG_MAX {
        while pos < n && (b[pos] == b' ' || b[pos] == b'\t' || b[pos] == b'\n') {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        let mut out: Vec<u8> = Vec::new();
        let mut quoted = false;
        while pos < n {
            let mut c = b[pos];
            pos += 1;
            if !quoted && (c == b' ' || c == b'\t' || c == b'\n') {
                break;
            }
            if c == b'"' {
                quoted = !quoted;
                continue;
            }
            if c == b'\\' && pos < n {
                c = b[pos];
                pos += 1;
            }
            out.push(c);
        }
        args.push(match String::from_utf8(out) {
            Ok(v) => v,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        });
    }
    args
}

/// Detect redirection operators outside double quotes using the same quoting rule as shell.c do_stage_cmd
/// (only `"` toggles quoting). Proposals containing any redirection are rejected until a strict target
/// whitelist is available, preventing truncation of arbitrary/sensitive files.
fn has_unquoted_redirection(s: &str) -> bool {
    let mut in_q = false;
    for b in s.bytes() {
        if b == b'"' {
            in_q = !in_q;
        } else if !in_q && (b == b'>' || b == b'<') {
            return true;
        }
    }
    false
}

/// The `shell` tool command guardrail. Returns `Err(AiError::Guard(...))` to reject a proposal (the message explains why).
/// True when a long option token can be expanded by EwokOS rm.c expand_long_option()
/// to `--recursive`. `recursive` is the only long option starting with `r`, so any
/// `--r...` prefix (optionally with `=...`) enables recursive deletion.
fn rm_long_option_is_recursive(tok: &str) -> bool {
    match tok.strip_prefix("--") {
        Some(rest) => {
            let name = match rest.find('=') {
                Some(pos) => &rest[..pos],
                None => rest,
            };
            !name.is_empty() && "recursive".starts_with(name)
        }
        None => false,
    }
}

/// True when an rm operand makes recursive deletion unsafe to approve statically:
/// absolute/home path, `.`/`..` (including any `..` path segment), or a glob wildcard.
fn rm_target_is_broad(tok: &str) -> bool {
    if tok.starts_with('/')
        || tok.starts_with('~')
        || tok == "."
        || tok.contains('*')
        || tok.contains('?')
        || tok.contains('[')
        || tok.contains(']')
        || tok.contains('$')
        || tok.contains('`')
        || tok.contains('(')
        || tok.contains(')')
    {
        return true;
    }
    tok.split('/').any(|seg| seg == "..")
}

pub fn check_shell_command(
    cmd: &str,
    deny_commands: &[String],
    disabled_tools: &[String],
) -> Result<(), AiError> {
    if disabled_tools.iter().any(|t| t == "shell") {
        return Err(AiError::Guard(
            "shell tool is disabled by disabled_tools".to_string(),
        ));
    }
    if is_c_blank(cmd) {
        return Err(AiError::Guard(
            "command is empty; proposal rejected".to_string(),
        ));
    }
    if cmd.contains('\n') || cmd.contains('\r') {
        return Err(AiError::Guard(
            "command contains a newline; the shell tool only allows single-line commands (separate steps with ;); proposal rejected".to_string(),
        ));
    }
    // Reject C0 controls (except tab) and DEL so NUL cannot truncate C argv/proposals and ESC cannot spoof terminals.
    if cmd.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
        return Err(AiError::Guard(
            "command contains disallowed control characters (only tab is permitted); proposal rejected".to_string(),
        ));
    }
    if cmd.len() > MAX_SHELL_CMD_BYTES {
        return Err(AiError::Guard(alloc::format!(
            "command length {} exceeds the {} byte limit; proposal rejected",
            cmd.len(),
            MAX_SHELL_CMD_BYTES
        )));
    }
    if cmd.contains("&&") {
        return Err(AiError::Guard(
            "command contains '&&', which EwokOS shell does not support; use ; to separate commands instead; proposal rejected".to_string(),
        ));
    }
    if has_unquoted_redirection(cmd) {
        return Err(AiError::Guard(
            "command contains shell redirection (> or <); AI proposals must not redirect input/output until a strict target whitelist is implemented; proposal rejected".to_string(),
        ));
    }

    let mut saw_cd = false;
    let mut saw_recursive_rm = false;

    for seg in split_unquoted_segments(cmd) {
        // Aligned with shell.c exec_segment: trim leading spaces/tabs, skip empty or # segments, strip one @ prefix, strip one trailing &
        let mut s = seg.trim_start_matches([' ', '\t']);
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(rest) = s.strip_prefix('@') {
            s = rest;
        }
        if let Some(rest) = s.strip_suffix('&') {
            s = rest;
        }

        for stage in split_pipe_stages(s) {
            let stage_cmd = truncate_redirection(stage);
            if is_c_blank(stage_cmd) {
                continue;
            }
            let raw_tokens = parse_cmain_args(stage_cmd);
            let mut tokens: Vec<String> = Vec::new();
            let mut skipping_env = true;
            for tok in raw_tokens {
                if skipping_env && is_env_assignment(&tok) {
                    continue;
                }
                skipping_env = false;
                tokens.push(tok);
            }
            if tokens.is_empty() || tokens[0].is_empty() {
                return Err(AiError::Guard(alloc::format!(
                    "subcommand is empty after parsing or its first token is empty; failing closed on {}; proposal rejected",
                    stage_cmd.trim()
                )));
            }
            let head = basename_of(&tokens[0]);
            if head.is_empty() {
                return Err(AiError::Guard(alloc::format!(
                    "subcommand path {} has no executable name; proposal rejected",
                    tokens[0]
                )));
            }

            let in_deny = deny_commands.iter().any(|d| d == head);
            let is_mkfs = deny_commands.iter().any(|d| d == "mkfs")
                && (head == "mkfs" || head.starts_with("mkfs."));
            if in_deny || is_mkfs {
                return Err(AiError::Guard(alloc::format!(
                    "first token of subcommand {} matched the deny_commands safeguard; proposal rejected",
                    head
                )));
            }

            if head == "cd" {
                saw_cd = true;
            }

            if head == "rm" {
                let mut recursive = false;
                let mut broad_target = false;
                let mut after_double_dash = false;
                for t in &tokens[1..] {
                    if !after_double_dash && t == "--" {
                        after_double_dash = true;
                        continue;
                    }
                    if !after_double_dash && t.starts_with("--") {
                        if rm_long_option_is_recursive(t) {
                            recursive = true;
                        }
                        continue;
                    }
                    if !after_double_dash && t.starts_with('-') && t.len() > 1 {
                        if t.contains('r') || t.contains('R') {
                            recursive = true;
                        }
                        continue;
                    }
                    if rm_target_is_broad(t) {
                        broad_target = true;
                    }
                }
                if recursive {
                    saw_recursive_rm = true;
                }
                if recursive && broad_target {
                    return Err(AiError::Guard(
                        "rm with a recursive flag and a broad target (absolute path, home, parent path, or wildcard) matched the safety guardrail; proposal rejected".to_string(),
                    ));
                }
            }

            if head == "dd" && tokens[1..].iter().any(|t| t.starts_with("of=")) {
                return Err(AiError::Guard(
                        "dd contains an of= write target argument, which matched the safety guardrail; proposal rejected".to_string(),
                    ));
            }
        }
    }

    if saw_cd && saw_recursive_rm {
        return Err(AiError::Guard(
            "recursive rm combined with cd in the same proposal matched the safety guardrail; proposal rejected".to_string(),
        ));
    }

    Ok(())
}

/// Read-only path guardrail: `deny_read_paths` takes precedence over all allows; `allowed_roots` matches by directory-segment boundary.
/// Returns the lexically normalized absolute path.
pub fn check_read_path(
    raw_path: &str,
    p: &dyn Platform,
    allowed_roots: &[String],
    deny_read_paths: &[String],
) -> Result<String, AiError> {
    let cwd = p.getcwd().unwrap_or_else(|_| "/".to_string());
    let abs = check_read_path_with_cwd(raw_path, &cwd, allowed_roots, deny_read_paths)?;
    // Lexical normalization cannot see symlinks; resolve the link components through the platform layer.
    if p.is_symlink(&abs) {
        return Err(AiError::Guard(alloc::format!(
            "path contains a symbolic link component and is rejected by the read-only path guardrail: {}; proposal rejected",
            abs
        )));
    }
    Ok(abs)
}

pub fn check_read_path_with_cwd(
    raw_path: &str,
    cwd: &str,
    allowed_roots: &[String],
    deny_read_paths: &[String],
) -> Result<String, AiError> {
    let abs = normalize_path(raw_path, cwd);
    if !is_path_allowed_with_cwd(&abs, cwd, allowed_roots, deny_read_paths, true) {
        return Err(AiError::Guard(alloc::format!(
            "path rejected by the read-only path guardrail (deny_read_paths or allowed_roots boundary): {}; proposal rejected",
            abs
        )));
    }
    Ok(abs)
}

/// Determine whether an already-computed or relative path is allowed to be read. When `abs_already_normalized` is false, normalize against `cwd` first.
pub fn is_path_allowed_with_cwd(
    path: &str,
    cwd: &str,
    allowed_roots: &[String],
    deny_read_paths: &[String],
    abs_already_normalized: bool,
) -> bool {
    let abs = if abs_already_normalized {
        path.to_string()
    } else {
        normalize_path(path, cwd)
    };

    for deny in deny_read_paths {
        let d = normalize_path(deny, cwd);
        if path_is_within(&abs, &d) {
            return false;
        }
    }
    if allowed_roots.is_empty() {
        return false;
    }
    allowed_roots
        .iter()
        .any(|root| path_is_within(&abs, &normalize_path(root, cwd)))
}

#[cfg(test)]
mod tests {
    use super::{
        parse_cmain_args, split_pipe_stages, split_unquoted_segments, truncate_redirection,
    };
    use alloc::string::{String, ToString};
    use alloc::vec::Vec;

    #[test]
    fn parse_cmain_args_matches_c_semantics() {
        assert_eq!(
            parse_cmain_args("  rm \"\"-rf\t/tmp/x  "),
            alloc::vec!["rm".to_string(), "-rf".to_string(), "/tmp/x".to_string()]
        );
        assert_eq!(
            parse_cmain_args("a\\ b \"c d\" \"\" x\\\"y"),
            alloc::vec![
                "a b".to_string(),
                "c d".to_string(),
                "".to_string(),
                "x\"y".to_string()
            ]
        );
        // Trailing lone backslash is preserved as-is
        assert_eq!(parse_cmain_args("abc\\"), alloc::vec!["abc\\".to_string()]);
        // Single quotes are not treated specially and are written into the token as-is
        assert_eq!(
            parse_cmain_args("echo 'x y'"),
            alloc::vec!["echo".to_string(), "'x".to_string(), "y'".to_string()]
        );
        // Multi-byte UTF-8 is not broken
        assert_eq!(
            parse_cmain_args("echo café"),
            alloc::vec!["echo".to_string(), "café".to_string()]
        );
        // Collect at most 64 tokens
        let long = (0..70)
            .map(|i| alloc::format!("t{}", i))
            .collect::<Vec<_>>()
            .join(" ");
        let parsed = parse_cmain_args(&long);
        assert_eq!(parsed.len(), 64);
        assert_eq!(parsed[63], "t63");
        // Whitespace only yields no tokens
        assert!(parse_cmain_args(" \t  ").is_empty());
    }

    #[test]
    fn split_and_truncate_helpers_match_shell_rules() {
        // shell.c find_unquoted_semicolon only treats `"` as quoting, so `;` inside '...' or after '\\' still splits.
        assert_eq!(
            split_unquoted_segments("a|b;c&d;'x;y'"),
            alloc::vec![
                "a|b".to_string(),
                "c&d".to_string(),
                "'x".to_string(),
                "y'".to_string()
            ]
        );
        assert_eq!(
            split_unquoted_segments("\\;reboot"),
            alloc::vec!["\\".to_string(), "reboot".to_string()]
        );
        assert_eq!(
            split_pipe_stages("echo \"a|b\" | c 'x|y'"),
            alloc::vec![
                "echo \"a|b\" ".to_string(),
                " c 'x".to_string(),
                "y'".to_string()
            ]
        );
        assert_eq!(truncate_redirection("rm -rf /tmp > out"), "rm -rf /tmp ");
        assert_eq!(truncate_redirection("echo \"a>b\" < in"), "echo \"a>b\" ");
    }

    #[test]
    fn empty_tokens_helper_uses_alloc_only() {
        let v: Vec<String> = parse_cmain_args("\"\"");
        assert_eq!(v, alloc::vec![String::new()]);
    }
}
