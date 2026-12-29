//! Pure lexical path utilities (no filesystem access, no symlink resolution, only `.`/`..` and segment-boundary handling).

use crate::platform::Platform;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Lexically normalize an absolute path: relative paths are joined with `cwd`, and `.` and `..` are resolved (never above root `/`).
pub fn normalize_path(path: &str, cwd: &str) -> String {
    let full = if path.starts_with('/') {
        path.to_string()
    } else if cwd.is_empty() || cwd == "/" {
        alloc::format!("/{}", path)
    } else {
        alloc::format!("{}/{}", cwd.trim_end_matches('/'), path)
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in full.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        "/".to_string()
    } else {
        alloc::format!("/{}", parts.join("/"))
    }
}

/// Directory-segment boundary match: `child` equals `root` or lies under `root/` (already normalized paths).
/// `/tmp` does not match `/tmpfoo`; `root == "/"` matches every absolute path.
pub fn path_is_within(child: &str, root: &str) -> bool {
    if root == "/" {
        return child.starts_with('/');
    }
    if child == root {
        return true;
    }
    let prefix_len = root.len();
    child.len() > prefix_len
        && child.starts_with(root)
        && child.as_bytes().get(prefix_len) == Some(&b'/')
}

/// Join two path fragments and lexically normalize the result.
pub fn join_path(dir: &str, name: &str) -> String {
    if name.starts_with('/') {
        normalize_path(name, "/")
    } else if dir == "/" {
        normalize_path(&alloc::format!("/{}", name), "/")
    } else {
        normalize_path(
            &alloc::format!("{}/{}", dir.trim_end_matches('/'), name),
            "/",
        )
    }
}

/// Get `$HOME` (falls back to `/home/root` when unset, empty, or all whitespace; trims trailing redundant `/`).
pub fn home_dir(p: &dyn Platform) -> String {
    let raw = p.getenv("HOME").unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "/home/root".to_string();
    }
    let trimmed_end = trimmed.trim_end_matches('/');
    if trimmed_end.is_empty() {
        "/".to_string()
    } else {
        trimmed_end.to_string()
    }
}

/// Replace `$HOME` in a string with the actual home directory.
pub fn expand_home(s: &str, home: &str) -> String {
    if s.contains("$HOME") {
        s.replace("$HOME", home)
    } else {
        s.to_string()
    }
}

/// Session ID contract: `[A-Za-z0-9_-]`, length 1-64.
pub fn is_valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}
