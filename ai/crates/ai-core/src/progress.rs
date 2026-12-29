//! CLI support for TTY thinking/progress presentation (section 4.2 CLI layer).
//!
//! All UI text goes exclusively to stderr so `ai ask --mode shell` stdout markers and machine consumers stay byte-compatible.
//! Rendering uses CR-based single-line redraw plus indented plain-text blocks (no cursor movement or ANSI color sequences),
//! bounds model-derived text, redacts the API key before display, and strips terminal control characters (fail-closed UI hygiene).

use crate::agent::{AgentEvent, AgentObserver};
use crate::json::{self, JsonValue};
use crate::llm::redact_secret;
use crate::platform::Platform;
use alloc::string::{String, ToString};

/// Preview mode shows the head and tail of long reasoning; full mode raises the display cap.
const PREVIEW_HEAD_CHARS: usize = 4096;
const PREVIEW_TAIL_CHARS: usize = 1024;
const FULL_MAX_CHARS: usize = 65_536;
/// Bound raw reasoning retained for display to at most 4 bytes per full-mode character.
const MAX_REASONING_BUFFER_BYTES: usize = FULL_MAX_CHARS * 4;
const MAX_STATUS_CHARS: usize = 120;
const MAX_TOOL_DETAIL_CHARS: usize = 96;
const REDRAW_INTERVAL_MS: u64 = 120;
const SPINNER_FRAMES: [&str; 4] = ["-", "\\", "|", "/"];

/// Controls how `ask`/`chat` presents thinking and tool progress on stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkingMode {
    /// Enable automatically when stderr is an interactive terminal and `EWOK_AI_THINKING` does not override it.
    Auto,
    /// Force the bounded preview block on stderr (even when stderr is redirected).
    Preview,
    /// Force a larger reasoning block on stderr (bounded by `FULL_MAX_CHARS`).
    Full,
    /// Disable all thinking/progress UI.
    Off,
}

/// Resolve thinking UI mode: explicit CLI flag > `EWOK_AI_THINKING` environment switch > TTY auto default.
pub fn resolve_thinking_mode(p: &dyn Platform, flag: Option<ThinkingMode>) -> ThinkingMode {
    if let Some(mode) = flag {
        return mode;
    }
    match p.getenv("EWOK_AI_THINKING").as_deref() {
        Some("0") | Some("off") | Some("false") => ThinkingMode::Off,
        Some("full") => ThinkingMode::Full,
        Some("1") | Some("on") | Some("true") | Some("preview") => ThinkingMode::Preview,
        _ => ThinkingMode::Auto,
    }
}

/// Remove C0/C1 control characters (including ESC) and carriage returns so model output cannot emit terminal escapes.
fn sanitize_terminal_text(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

fn flatten_detail(text: &str, max_chars: usize) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .filter(|c| !c.is_control())
        .collect();
    cleaned.chars().take(max_chars).collect()
}

fn arg_string<'a>(value: &'a JsonValue, key: &str) -> Option<&'a str> {
    value.get(key).and_then(|v| v.as_str())
}

fn tool_detail(name: &str, arguments: &str) -> String {
    let parsed = json::parse(arguments).ok();
    let summary = match (name, parsed.as_ref()) {
        ("shell", Some(v)) => match arg_string(v, "command") {
            Some(cmd) => alloc::format!("propose command: {}", cmd),
            None => "propose shell command (invalid arguments)".to_string(),
        },
        ("read_file", Some(v)) => {
            alloc::format!("path={}", arg_string(v, "path").unwrap_or("(missing path)"))
        }
        ("grep", Some(v)) => alloc::format!(
            "pattern={} path={}",
            arg_string(v, "pattern").unwrap_or(""),
            arg_string(v, "path").unwrap_or(".")
        ),
        ("glob", Some(v)) => alloc::format!(
            "pattern={} path={}",
            arg_string(v, "pattern").unwrap_or(""),
            arg_string(v, "path").unwrap_or(".")
        ),
        _ => return alloc::format!("{} argument bytes", arguments.len()),
    };
    flatten_detail(&summary, MAX_TOOL_DETAIL_CHARS)
}

fn write_stderr(p: &mut dyn Platform, text: &str) {
    let _ = p.write_stderr(text.as_bytes());
}

fn write_indented_block(p: &mut dyn Platform, text: &str) {
    let mut lines: alloc::vec::Vec<&str> = text.split('\n').collect();
    while lines.last() == Some(&"") {
        lines.pop();
    }
    for line in lines {
        write_stderr(p, "  | ");
        write_stderr(p, line);
        write_stderr(p, "\n");
    }
}

/// Default observer used by the CLI; writes only to `Platform::write_stderr`.
pub struct TuiProgress {
    active: bool,
    full: bool,
    secret: String,
    line_open: bool,
    last_status_chars: usize,
    spinner_frame: usize,
    last_draw_ms: u64,
    model_started_ms: u64,
    step: usize,
    max_steps: usize,
    total_reasoning_chars: usize,
    reasoning_buf: String,
    /// Uncommitted redacted tail holding at least `secret.len() - 1` bytes so secrets split across deltas/buffer caps stay intact.
    redact_tail: String,
}

impl TuiProgress {
    /// Create a progress observer; `Auto` activates only when `p.is_stderr_tty()` is true.
    pub fn new(p: &dyn Platform, mode: ThinkingMode, secret: &str) -> Self {
        let active = match mode {
            ThinkingMode::Auto => p.is_stderr_tty(),
            ThinkingMode::Preview | ThinkingMode::Full => true,
            ThinkingMode::Off => false,
        };
        Self {
            active,
            full: mode == ThinkingMode::Full,
            secret: secret.to_string(),
            line_open: false,
            last_status_chars: 0,
            spinner_frame: 0,
            last_draw_ms: 0,
            model_started_ms: 0,
            step: 0,
            max_steps: 0,
            total_reasoning_chars: 0,
            reasoning_buf: String::new(),
            redact_tail: String::new(),
        }
    }

    /// Clear any in-place status line and close the progress block before final answer or error output.
    pub fn finish(&mut self, p: &mut dyn Platform) {
        self.clear_status(p);
    }

    /// Emit an `[answer]` section divider on stderr so the stdout answer starts below progress output.
    pub fn begin_answer(&mut self, p: &mut dyn Platform) {
        if !self.active {
            return;
        }
        self.clear_status(p);
        write_stderr(p, "[answer]\n");
    }

    fn clear_status(&mut self, p: &mut dyn Platform) {
        if self.line_open {
            write_stderr(p, "\r");
            let padding = " ".repeat(self.last_status_chars);
            write_stderr(p, &padding);
            write_stderr(p, "\r");
            self.line_open = false;
            self.last_status_chars = 0;
        }
    }

    fn draw_status(&mut self, p: &mut dyn Platform, detail: &str, force: bool) {
        if !self.active {
            return;
        }
        let now = p.time_ms();
        if !force && now.saturating_sub(self.last_draw_ms) < REDRAW_INTERVAL_MS {
            return;
        }
        self.last_draw_ms = now;
        let elapsed_ms = now.saturating_sub(self.model_started_ms);
        let elapsed_tenths = elapsed_ms / 100;
        let detail_flat = flatten_detail(detail, 48);
        let status = alloc::format!(
            "[thinking] {} step {}/{} | {}.{}s | {} chars | {}",
            SPINNER_FRAMES[self.spinner_frame % SPINNER_FRAMES.len()],
            self.step,
            self.max_steps,
            elapsed_tenths / 10,
            elapsed_tenths % 10,
            self.total_reasoning_chars,
            detail_flat
        );
        let status_chars = status.chars().count().min(MAX_STATUS_CHARS);
        let prefix = if self.line_open { "\r" } else { "" };
        write_stderr(p, prefix);
        write_stderr(p, &status);
        if self.last_status_chars > status_chars {
            write_stderr(p, &" ".repeat(self.last_status_chars - status_chars));
        }
        if !self.line_open {
            self.line_open = true;
        }
        self.last_status_chars = self.last_status_chars.max(status_chars);
        self.spinner_frame = (self.spinner_frame + 1) % SPINNER_FRAMES.len();
    }

    /// Commit only redacted text outside the cross-chunk key holdback window into the bounded display buffer.
    fn flush_redact_tail(&mut self, final_flush: bool) {
        let mut safe = redact_secret(&self.redact_tail, &self.secret);
        if !final_flush {
            let keep_bytes = self.secret.len().saturating_sub(1);
            if safe.len() > keep_bytes {
                let mut cut = safe.len() - keep_bytes;
                while cut > 0 && !safe.is_char_boundary(cut) {
                    cut -= 1;
                }
                let mut new_tail = safe[cut..].to_string();
                let commit = safe[..cut].to_string();
                self.redact_tail = core::mem::take(&mut new_tail);
                safe = commit;
            } else {
                return;
            }
        } else {
            self.redact_tail.clear();
        }

        let remaining = MAX_REASONING_BUFFER_BYTES.saturating_sub(self.reasoning_buf.len());
        let mut take = remaining.min(safe.len());
        while take > 0 && !safe.is_char_boundary(take) {
            take -= 1;
        }
        if take > 0 {
            self.reasoning_buf.push_str(&safe[..take]);
        }
    }

    fn render_reasoning(&mut self, p: &mut dyn Platform) {
        let redacted = redact_secret(&self.reasoning_buf, &self.secret);
        let clean = sanitize_terminal_text(&redacted);
        if clean.trim().is_empty() {
            return;
        }
        let chars: alloc::vec::Vec<char> = clean.chars().collect();
        let (body, truncated) = if self.full {
            let shown: String = chars.iter().take(FULL_MAX_CHARS).copied().collect();
            (shown, chars.len() > FULL_MAX_CHARS)
        } else if chars.len() > PREVIEW_HEAD_CHARS + PREVIEW_TAIL_CHARS {
            let head: String = chars.iter().take(PREVIEW_HEAD_CHARS).copied().collect();
            let tail: String = chars[chars.len() - PREVIEW_TAIL_CHARS..]
                .iter()
                .copied()
                .collect();
            (alloc::format!("{}\n...\n{}", head, tail), true)
        } else {
            (clean, false)
        };

        write_stderr(
            p,
            &alloc::format!(
                "[thinking] step {} | {} reasoning chars{}:\n",
                self.step,
                self.total_reasoning_chars,
                if truncated { " (preview)" } else { "" }
            ),
        );
        write_indented_block(p, &body);
        if truncated {
            write_stderr(
                p,
                "  | ... (use --thinking-full or EWOK_AI_THINKING=full for a larger limit)\n",
            );
        }
        write_stderr(p, "\n");
    }
}

impl AgentObserver for TuiProgress {
    fn enabled(&self) -> bool {
        self.active
    }

    fn on_event(&mut self, p: &mut dyn Platform, event: &AgentEvent) {
        if !self.active {
            return;
        }
        match event {
            AgentEvent::ModelStarted { step, max_steps } => {
                self.clear_status(p);
                self.step = *step;
                self.max_steps = *max_steps;
                self.model_started_ms = p.time_ms();
                self.last_draw_ms = self.model_started_ms.saturating_sub(REDRAW_INTERVAL_MS);
                self.spinner_frame = 0;
                self.total_reasoning_chars = 0;
                self.reasoning_buf.clear();
                self.redact_tail.clear();
                self.draw_status(p, "connecting to model", true);
            }
            AgentEvent::ReasoningDelta(text) => {
                self.total_reasoning_chars = self
                    .total_reasoning_chars
                    .saturating_add(text.chars().count());
                self.redact_tail.push_str(text);
                self.flush_redact_tail(false);
                self.draw_status(p, "receiving model reasoning", false);
            }
            AgentEvent::ModelFinished => {
                self.flush_redact_tail(true);
                self.clear_status(p);
                if self.reasoning_buf.trim().is_empty() {
                    write_stderr(
                        p,
                        &alloc::format!(
                            "[thinking] step {} completed (model returned no reasoning content)\n",
                            self.step
                        ),
                    );
                } else {
                    self.render_reasoning(p);
                }
            }
            AgentEvent::ToolStarted { name, arguments } => {
                self.clear_status(p);
                let safe_name = flatten_detail(name, 32);
                let detail = tool_detail(name, arguments);
                write_stderr(p, &alloc::format!("[tool] {} | {}\n", safe_name, detail));
            }
            AgentEvent::ToolFinished {
                name,
                is_error,
                output_bytes,
            } => {
                self.clear_status(p);
                let safe_name = flatten_detail(name, 32);
                let status = if *is_error {
                    "rejected or failed"
                } else {
                    "ok"
                };
                write_stderr(
                    p,
                    &alloc::format!(
                        "[tool] {} | {} ({} output bytes)\n",
                        safe_name,
                        status,
                        output_bytes
                    ),
                );
            }
        }
    }
}
