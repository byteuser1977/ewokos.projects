//! CLI entry point `ai_cli_run` (shared by both platforms' `main`; contract in §4.4).

use crate::agent::{AgentLoop, StopReason};
use crate::config::{validate_base_url, Config, DEFAULT_BASE_URL, DEFAULT_MODEL};
use crate::context::Context;
use crate::http::HttpClient;
use crate::json::{self, JsonValue};
use crate::llm::openai::OpenAiAdapter;
use crate::llm::{redact_secret, LlmAdapter, MockAdapter};
use crate::pathutil::{expand_home, home_dir, is_valid_session_id, join_path, normalize_path};
use crate::platform::Platform;
use crate::progress::{resolve_thinking_mode, ThinkingMode, TuiProgress};
use crate::session::{Session, SessionEvent};
use crate::types::{AgentOptions, AiError};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const SHELL_CMD_MARKER: &str = "@@EWOK_AI_CMD@@";
pub const MAX_STDIN_PROMPT_BYTES: usize = 1024 * 1024;
pub const MAX_CHAT_LINE_BYTES: usize = 1024 * 1024;

const USAGE: &str = "\
Usage:
  ai ask [--mode shell] [--session ID] [--provider P] [--thinking | --thinking-full | --no-thinking] [prompt]
  ai chat [--session ID] [--provider P] [--thinking | --thinking-full | --no-thinking]
  ai session list
  ai session show <ID>
  ai model [show]
  ai model set [--url URL] [--model MODEL] [--api-key-stdin]
  ai config
provider P: deepseek | openai | mock; session ID: [A-Za-z0-9_-]{1,64}\n";

fn out_str(p: &mut dyn Platform, s: &str) {
    let _ = p.write_stdout(s.as_bytes());
}

fn err_str(p: &mut dyn Platform, s: &str) {
    let _ = p.write_stderr(s.as_bytes());
}

fn summarize(text: &str, max_chars: usize) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    flat.chars().take(max_chars).collect()
}

fn write_audit(
    p: &mut dyn Platform,
    session_id: &str,
    cfg: &Config,
    prompt_summary: &str,
    proposal: Option<&str>,
    error: Option<&str>,
    secret_key: &str,
) {
    let home = home_dir(p);
    let dir = join_path(&home, ".ai");
    let path = join_path(&dir, "audit.jsonl");

    let ps = redact_secret(prompt_summary, secret_key);
    let proposal_json = match proposal {
        Some(cmd) => JsonValue::String(redact_secret(cmd, secret_key)),
        None => JsonValue::Null,
    };
    let error_json = match error {
        Some(msg) => JsonValue::String(redact_secret(msg, secret_key)),
        None => JsonValue::Null,
    };

    let obj = JsonValue::object(alloc::vec![
        ("ts", p.time_ms().into()),
        ("session", session_id.into()),
        ("provider", cfg.provider.as_str().into()),
        ("model", cfg.model.as_str().into()),
        ("prompt_summary", ps.clone().into()),
        ("proposal", proposal_json),
        ("error", error_json),
    ]);
    let line = alloc::format!("{}\n", json::to_string(&obj));

    let mkdir_res = p.mkdirs_0700(&dir);
    let write_res = p.append_file_0600(&path, line.as_bytes());
    let wrote = mkdir_res.is_ok() && write_res.is_ok();
    if !wrote {
        err_str(p, "ai: warning: failed to write audit log audit.jsonl\n");
    }
    let summary = summarize(
        &alloc::format!(
            "ai audit: session={} provider={} status={} prompt={}",
            session_id,
            cfg.provider,
            if wrote { "ok" } else { "write-failed" },
            ps
        ),
        160,
    );
    p.klog_summary(&summary);
}

/// Best-effort secret for redaction only, used on paths where `load_api_key` has not succeeded yet
/// or failed. The value is only passed to `redact_secret` and is never printed or persisted.
fn redaction_secret(p: &dyn Platform, cfg: &Config) -> String {
    if let Some(env_key) = p.getenv("EWOK_AI_API_KEY") {
        let trimmed = env_key.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if !cfg.api_key_file.is_empty() {
        if let Ok(bytes) = p.read_file(&cfg.api_key_file, 8192) {
            let text = String::from_utf8_lossy(&bytes).trim().to_string();
            if !text.is_empty() {
                return text;
            }
        }
    }
    String::new()
}

fn write_config_warnings_audit(p: &mut dyn Platform, session_id: &str, cfg: &Config) {
    if cfg.warnings.is_empty() {
        return;
    }
    let joined = cfg.warnings.join(" | ");
    let secret = redaction_secret(&*p, cfg);
    write_audit(
        p,
        session_id,
        cfg,
        "",
        None,
        Some(&alloc::format!("config warning: {}", joined)),
        &secret,
    );
}

struct ParsedFlags {
    session: Option<String>,
    provider: Option<String>,
    mode_shell: bool,
    prompt: Option<String>,
    thinking: Option<ThinkingMode>,
}

fn parse_thinking_flag(a: &str) -> Option<ThinkingMode> {
    match a {
        "--thinking" => Some(ThinkingMode::Preview),
        "--thinking-full" => Some(ThinkingMode::Full),
        "--no-thinking" => Some(ThinkingMode::Off),
        _ => None,
    }
}

fn flag_value(args: &[String], i: &mut usize, name: &str) -> Result<String, AiError> {
    let arg = &args[*i];
    let prefix_eq = alloc::format!("{}=", name);
    if let Some(v) = arg.strip_prefix(&prefix_eq) {
        return Ok(v.to_string());
    }
    if arg == name {
        if *i + 1 >= args.len() {
            return Err(AiError::InvalidArg(alloc::format!(
                "argument {} is missing a value",
                name
            )));
        }
        *i += 1;
        return Ok(args[*i].clone());
    }
    Err(AiError::InvalidArg(alloc::format!(
        "unknown argument {}",
        arg
    )))
}

fn validate_provider(p: &str) -> Result<(), AiError> {
    if p == "deepseek" || p == "openai" || p == "mock" {
        Ok(())
    } else {
        Err(AiError::InvalidArg(alloc::format!(
            "invalid --provider {} (only deepseek/openai/mock are supported)",
            p
        )))
    }
}

fn validate_session_opt(s: &Option<String>) -> Result<(), AiError> {
    if let Some(id) = s {
        if !is_valid_session_id(id) {
            return Err(AiError::InvalidArg(alloc::format!(
                "invalid session ID '{}': only [A-Za-z0-9_-] with length 1-64 are allowed",
                id
            )));
        }
    }
    Ok(())
}

fn parse_ask_flags(args: &[String]) -> Result<ParsedFlags, AiError> {
    let mut out = ParsedFlags {
        session: None,
        provider: None,
        mode_shell: false,
        prompt: None,
        thinking: None,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if let Some(mode) = parse_thinking_flag(a) {
            out.thinking = Some(mode);
        } else if a == "--mode" || a.starts_with("--mode=") {
            let v = flag_value(args, &mut i, "--mode")?;
            if v != "shell" {
                return Err(AiError::InvalidArg(alloc::format!(
                    "unsupported --mode {} (only shell is supported)",
                    v
                )));
            }
            out.mode_shell = true;
        } else if a == "--session" || a.starts_with("--session=") {
            out.session = Some(flag_value(args, &mut i, "--session")?);
        } else if a == "--provider" || a.starts_with("--provider=") {
            out.provider = Some(flag_value(args, &mut i, "--provider")?);
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(AiError::InvalidArg(alloc::format!("unknown option {}", a)));
        } else {
            if out.prompt.is_some() {
                return Err(AiError::InvalidArg(
                    "ask accepts only one [prompt] positional argument (pass multiple words as a single quoted argument)".to_string(),
                ));
            }
            out.prompt = Some(a.clone());
        }
        i += 1;
    }
    if let Some(p) = &out.provider {
        validate_provider(p)?;
    }
    validate_session_opt(&out.session)?;
    Ok(out)
}

fn parse_chat_flags(args: &[String]) -> Result<ParsedFlags, AiError> {
    let mut out = ParsedFlags {
        session: None,
        provider: None,
        mode_shell: false,
        prompt: None,
        thinking: None,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if let Some(mode) = parse_thinking_flag(a) {
            out.thinking = Some(mode);
        } else if a == "--session" || a.starts_with("--session=") {
            out.session = Some(flag_value(args, &mut i, "--session")?);
        } else if a == "--provider" || a.starts_with("--provider=") {
            out.provider = Some(flag_value(args, &mut i, "--provider")?);
        } else {
            return Err(AiError::InvalidArg(alloc::format!(
                "chat does not accept argument {}",
                a
            )));
        }
        i += 1;
    }
    if let Some(p) = &out.provider {
        validate_provider(p)?;
    }
    validate_session_opt(&out.session)?;
    Ok(out)
}

fn read_stdin_to_end(p: &mut dyn Platform, max_bytes: usize) -> Result<String, AiError> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match p.read_stdin(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len().saturating_add(n) > max_bytes {
                    return Err(AiError::InvalidArg(alloc::format!(
                        "stdin input exceeds the {} byte limit",
                        max_bytes
                    )));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) => {
                return Err(AiError::Io(alloc::format!(
                    "failed to read stdin: {}",
                    e.message()
                )))
            }
        }
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn build_context(cfg: &Config, p: &dyn Platform) -> Context {
    let cwd = p.getcwd().unwrap_or_else(|_| "/".to_string());
    let path_env = p.getenv("PATH").unwrap_or_default();
    Context::with_base_bundle(cfg.clone(), cwd, path_env)
}

fn make_adapter(cfg: &Config, key: &str, session: &Session) -> Box<dyn LlmAdapter> {
    if cfg.provider == "mock" {
        Box::new(MockAdapter::new(
            cfg.mock_script.clone(),
            session.assistant_event_count(),
        ))
    } else {
        Box::new(OpenAiAdapter {
            base_url: cfg.base_url.clone(),
            api_key: key.to_string(),
            model: cfg.model.clone(),
            timeout_ms: cfg.timeout_ms,
        })
    }
}

fn agent_options(cfg: &Config) -> AgentOptions {
    AgentOptions {
        max_steps: cfg.max_steps,
        max_tokens: cfg.max_tokens,
        temperature: cfg.temperature,
    }
}

fn cmd_ask(args: &[String], p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32 {
    let flags = match parse_ask_flags(args) {
        Ok(f) => f,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n{}", e.message(), USAGE));
            return e.exit_code();
        }
    };
    let mut cfg = match Config::load(p) {
        Ok(c) => c,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };
    if let Some(pr) = &flags.provider {
        cfg.provider = pr.clone();
    }
    if let Err(e) = ensure_model_ready(p, &mut cfg, flags.provider.as_deref()) {
        err_str(p, &alloc::format!("ai: {}\n", e.message()));
        return e.exit_code();
    }

    let session_id = flags
        .session
        .clone()
        .unwrap_or_else(|| "default".to_string());
    // Validate arguments and config before reading stdin to avoid blocking on input when arguments are invalid
    let prompt = match &flags.prompt {
        Some(s) => s.clone(),
        None => match read_stdin_to_end(p, MAX_STDIN_PROMPT_BYTES) {
            Ok(s) => s,
            Err(e) => {
                err_str(p, &alloc::format!("ai: {}\n", e.message()));
                return e.exit_code();
            }
        },
    };
    let prompt_summary = summarize(&prompt, 200);

    let mut session = match Session::open(p, &cfg.session_dir, &session_id) {
        Ok(s) => s,
        Err(e) => {
            let secret = redaction_secret(&*p, &cfg);
            let msg = redact_secret(e.message(), &secret);
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                None,
                Some(&msg),
                &secret,
            );
            err_str(p, &alloc::format!("ai: {}\n", msg));
            return e.exit_code();
        }
    };

    write_config_warnings_audit(p, &session_id, &cfg);

    let (key, _) = match cfg.load_api_key(p) {
        Ok(v) => v,
        Err(e) => {
            let secret = redaction_secret(&*p, &cfg);
            let msg = redact_secret(e.message(), &secret);
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                None,
                Some(&msg),
                &secret,
            );
            err_str(p, &alloc::format!("ai: {}\n", msg));
            return e.exit_code();
        }
    };

    let ctx = build_context(&cfg, p);
    let mut adapter = make_adapter(&cfg, &key, &session);
    let agent = AgentLoop::new(agent_options(&cfg));
    let thinking_mode = resolve_thinking_mode(p, flags.thinking);
    let mut progress = TuiProgress::new(p, thinking_mode, &key);

    // Never persist or send a configured API key pasted into the user prompt (P1-6 / §9.2.3).
    let model_prompt = redact_secret(&prompt, &key);
    match agent.run_with_observer(
        &ctx,
        p,
        h,
        adapter.as_mut(),
        &mut session,
        &model_prompt,
        &mut progress,
    ) {
        Ok(outcome) => {
            progress.begin_answer(p);
            let proposal_for_marker = if flags.mode_shell {
                outcome.proposal.as_deref().filter(|cmd| {
                    !cmd.trim().is_empty() && !cmd.contains('\n') && !cmd.contains('\r')
                })
            } else {
                None
            };

            if let Some(cmd) = proposal_for_marker {
                let clean_body = outcome
                    .answer
                    .replace(SHELL_CMD_MARKER, "[command marker]")
                    .trim_end_matches(['\n', '\r'])
                    .to_string();
                if clean_body.is_empty() {
                    out_str(p, &alloc::format!("{}{}\n", SHELL_CMD_MARKER, cmd));
                } else {
                    out_str(
                        p,
                        &alloc::format!("{}\n{}{}\n", clean_body, SHELL_CMD_MARKER, cmd),
                    );
                }
            } else {
                let body = outcome.answer.trim_end_matches(['\n', '\r']);
                if body.is_empty() {
                    out_str(p, "\n");
                } else {
                    out_str(p, &alloc::format!("{}\n", body));
                }
            }

            let audit_err = match outcome.stop_reason {
                StopReason::GuardRejected | StopReason::MaxSteps => Some(outcome.answer.as_str()),
                _ => None,
            };
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                outcome.proposal.as_deref(),
                audit_err,
                &key,
            );
            0
        }
        Err(e) => {
            progress.finish(p);
            let msg = redact_secret(e.message(), &key);
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                None,
                Some(&msg),
                &key,
            );
            err_str(p, &alloc::format!("ai: {}\n", msg));
            e.exit_code()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_line(
    line: &str,
    cfg: &Config,
    ctx: &Context,
    agent: &AgentLoop,
    adapter: &mut dyn LlmAdapter,
    session: &mut Session,
    thinking_and_key: (Option<ThinkingMode>, &str),
    p: &mut dyn Platform,
    h: &mut dyn HttpClient,
) -> Option<i32> {
    let (thinking_flag, key) = thinking_and_key;
    // Return value: Some(code) means the REPL exits immediately; None means continue to the next round
    let trimmed = line.trim();
    if trimmed == "exit" || trimmed == "quit" {
        return Some(0);
    }
    if trimmed.is_empty() {
        return None;
    }

    let prompt_summary = summarize(trimmed, 200);
    let thinking_mode = resolve_thinking_mode(p, thinking_flag);
    let mut progress = TuiProgress::new(p, thinking_mode, key);
    // Never persist or send a configured API key pasted into the chat input (P1-6 / §9.2.3).
    let model_input = redact_secret(trimmed, key);
    match agent.run_with_observer(ctx, p, h, adapter, session, &model_input, &mut progress) {
        Ok(outcome) => {
            progress.begin_answer(p);
            let body = outcome.answer.trim_end_matches(['\n', '\r']);
            out_str(p, &alloc::format!("{}\n", body));
            if let Some(cmd) = &outcome.proposal {
                out_str(p, &alloc::format!("proposed command: {}\n", cmd));
            }
            let audit_err = match outcome.stop_reason {
                StopReason::GuardRejected | StopReason::MaxSteps => Some(outcome.answer.as_str()),
                _ => None,
            };
            write_audit(
                p,
                &session.id,
                cfg,
                &prompt_summary,
                outcome.proposal.as_deref(),
                audit_err,
                key,
            );
            None
        }
        Err(e) => {
            progress.finish(p);
            let msg = redact_secret(e.message(), key);
            write_audit(p, &session.id, cfg, &prompt_summary, None, Some(&msg), key);
            err_str(p, &alloc::format!("ai: {}\n", msg));
            Some(e.exit_code())
        }
    }
}

fn cmd_chat(args: &[String], p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32 {
    let flags = match parse_chat_flags(args) {
        Ok(f) => f,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n{}", e.message(), USAGE));
            return e.exit_code();
        }
    };
    let mut cfg = match Config::load(p) {
        Ok(c) => c,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };
    if let Some(pr) = &flags.provider {
        cfg.provider = pr.clone();
    }
    if let Err(e) = ensure_model_ready(p, &mut cfg, flags.provider.as_deref()) {
        err_str(p, &alloc::format!("ai: {}\n", e.message()));
        return e.exit_code();
    }
    let session_id = flags
        .session
        .clone()
        .unwrap_or_else(|| "default".to_string());

    let mut session = match Session::open(p, &cfg.session_dir, &session_id) {
        Ok(s) => s,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };

    write_config_warnings_audit(p, &session_id, &cfg);

    let (key, _) = match cfg.load_api_key(p) {
        Ok(v) => v,
        Err(e) => {
            let secret = redaction_secret(&*p, &cfg);
            let msg = redact_secret(e.message(), &secret);
            write_audit(p, &session_id, &cfg, "", None, Some(&msg), &secret);
            err_str(p, &alloc::format!("ai: {}\n", msg));
            return e.exit_code();
        }
    };

    let ctx = build_context(&cfg, p);
    let agent = AgentLoop::new(agent_options(&cfg));
    let mut adapter = make_adapter(&cfg, &key, &session);

    let mut pending: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 1024];
    let mut eof = false;

    loop {
        while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
            let row: Vec<u8> = pending.drain(..=pos).collect();
            let line_str = String::from_utf8_lossy(&row[..row.len() - 1]).into_owned();
            if let Some(code) = handle_chat_line(
                &line_str,
                &cfg,
                &ctx,
                &agent,
                adapter.as_mut(),
                &mut session,
                (flags.thinking, &key),
                p,
                h,
            ) {
                return code;
            }
        }
        if pending.len() > MAX_CHAT_LINE_BYTES {
            err_str(
                p,
                &alloc::format!(
                    "ai: chat input line exceeds the {} byte limit\n",
                    MAX_CHAT_LINE_BYTES
                ),
            );
            return 2;
        }

        if eof {
            if !pending.is_empty() {
                let tail = String::from_utf8_lossy(&pending).into_owned();
                pending.clear();
                if let Some(code) = handle_chat_line(
                    &tail,
                    &cfg,
                    &ctx,
                    &agent,
                    adapter.as_mut(),
                    &mut session,
                    (flags.thinking, &key),
                    p,
                    h,
                ) {
                    return code;
                }
            }
            break;
        }

        match p.read_stdin(&mut chunk) {
            Ok(0) => eof = true,
            Ok(n) => pending.extend_from_slice(&chunk[..n]),
            Err(e) => {
                err_str(
                    p,
                    &alloc::format!("ai: failed to read stdin {}\n", e.message()),
                );
                return e.exit_code();
            }
        }
    }

    0
}

fn cmd_session(args: &[String], p: &mut dyn Platform) -> i32 {
    if args.is_empty() {
        err_str(
            p,
            &alloc::format!("ai: missing session subcommand\n{}", USAGE),
        );
        return 2;
    }
    let cfg = match Config::load(p) {
        Ok(c) => c,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };

    match args[0].as_str() {
        "list" => {
            if args.len() != 1 {
                err_str(p, "ai: session list does not accept extra arguments\n");
                return 2;
            }
            let mut names = match p.list_dir(&cfg.session_dir) {
                Ok(n) => n,
                Err(_) => return 0, // Treat a missing directory as an empty list
            };
            names.sort();
            for name in names {
                if !name.ends_with(".jsonl") {
                    continue;
                }
                let stem = &name[..name.len() - ".jsonl".len()];
                if !is_valid_session_id(stem) {
                    continue;
                }
                match Session::open(p, &cfg.session_dir, stem) {
                    Ok(s) => {
                        let last_ts = s.events.last().map(|e| e.ts()).unwrap_or(0);
                        let mut first_summary = String::new();
                        for ev in &s.events {
                            if let SessionEvent::User { text, .. } = ev {
                                first_summary = summarize(text, 60);
                                break;
                            }
                        }
                        out_str(
                            p,
                            &alloc::format!(
                                "{}\tevents={}\tlast_ts={}\t{}\n",
                                stem,
                                s.events.len(),
                                last_ts,
                                first_summary
                            ),
                        );
                    }
                    Err(e) => {
                        err_str(
                            p,
                            &alloc::format!(
                                "ai: warning: failed to read session {}: {}\n",
                                stem,
                                e.message()
                            ),
                        );
                    }
                }
            }
            0
        }
        "show" => {
            if args.len() != 2 {
                err_str(p, "ai: usage: ai session show <ID>\n");
                return 2;
            }
            let id = &args[1];
            if !is_valid_session_id(id) {
                err_str(p, &alloc::format!("ai: invalid session ID {}\n", id));
                return 2;
            }
            let path = join_path(&cfg.session_dir, &alloc::format!("{}.jsonl", id));
            if p.file_mode(&path).is_err() {
                err_str(p, &alloc::format!("ai: session does not exist: {}\n", id));
                return 2;
            }
            let s = match Session::open(p, &cfg.session_dir, id) {
                Ok(s) => s,
                Err(e) => {
                    err_str(p, &alloc::format!("ai: {}\n", e.message()));
                    return e.exit_code();
                }
            };
            out_str(p, &alloc::format!("session: {}\n", id));
            for ev in &s.events {
                match ev {
                    SessionEvent::User { ts, text } => {
                        out_str(p, &alloc::format!("user [{}]: {}\n", ts, text));
                    }
                    SessionEvent::Assistant {
                        ts,
                        content,
                        tool_calls,
                        ..
                    } => {
                        out_str(p, &alloc::format!("assistant [{}]: {}\n", ts, content));
                        for tc in tool_calls {
                            out_str(
                                p,
                                &alloc::format!(
                                    "  tool_call[{}] {} {}\n",
                                    tc.id,
                                    tc.name,
                                    tc.arguments
                                ),
                            );
                        }
                    }
                    SessionEvent::ToolResult {
                        ts, name, content, ..
                    } => {
                        out_str(p, &alloc::format!("tool[{}] [{}]: {}\n", name, ts, content));
                    }
                }
            }
            0
        }
        _ => {
            err_str(
                p,
                &alloc::format!("ai: unknown session subcommand {}\n", args[0]),
            );
            2
        }
    }
}

fn cmd_config(p: &mut dyn Platform) -> i32 {
    let cfg = match Config::load(p) {
        Ok(c) => c,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };
    if !cfg.warnings.is_empty() {
        err_str(
            p,
            &alloc::format!("ai: config warning: {}\n", cfg.warnings.join(" | ")),
        );
    }
    let source = cfg.api_key_source_label(p);
    let text = json::to_string(&cfg.to_public_json(&source));
    out_str(p, &alloc::format!("{}\n", text));
    0
}

fn validate_model_name(s: &str) -> Result<(), AiError> {
    if s.trim().is_empty() {
        return Err(AiError::InvalidArg("--model must not be empty".to_string()));
    }
    if s.len() > 256 {
        return Err(AiError::InvalidArg(
            "model name exceeds the 256-byte limit".to_string(),
        ));
    }
    if s.chars().any(|c| c.is_control()) {
        return Err(AiError::InvalidArg(
            "model name must not contain control characters".to_string(),
        ));
    }
    Ok(())
}

fn validate_api_key_arg(s: &str) -> Result<String, AiError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(AiError::InvalidArg(
            "--api-key must not be empty".to_string(),
        ));
    }
    if trimmed.len() > 4096 {
        return Err(AiError::InvalidArg(
            "API key exceeds the 4096-byte limit".to_string(),
        ));
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(AiError::InvalidArg(
            "API key must not contain whitespace or control characters".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

fn parent_dir_of(path: &str) -> String {
    match path.rfind('/') {
        Some(0) | None => "/".to_string(),
        Some(pos) => path[..pos].to_string(),
    }
}

struct ModelSetArgs {
    url: Option<String>,
    model: Option<String>,
    api_key: Option<String>,
    api_key_stdin: bool,
}

fn parse_model_args(args: &[String]) -> Result<ModelSetArgs, AiError> {
    let mut out = ModelSetArgs {
        url: None,
        model: None,
        api_key: None,
        api_key_stdin: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--url" || a.starts_with("--url=") {
            out.url = Some(flag_value(args, &mut i, "--url")?);
        } else if a == "--model" || a.starts_with("--model=") {
            out.model = Some(flag_value(args, &mut i, "--model")?);
        } else if a == "--api-key" || a.starts_with("--api-key=") {
            return Err(AiError::InvalidArg(
                "--api-key on the command line is disabled because it exposes the key in process arguments; use --api-key-stdin, EWOK_AI_API_KEY, or the interactive setup wizard"
                    .to_string(),
            ));
        } else if a == "--api-key-stdin" {
            out.api_key_stdin = true;
        } else if a.starts_with("--api-key-stdin=") {
            return Err(AiError::InvalidArg(
                "--api-key-stdin does not take a value; pipe the key to stdin instead".to_string(),
            ));
        } else {
            return Err(AiError::InvalidArg(alloc::format!(
                "ai model set does not accept argument {}",
                a
            )));
        }
        i += 1;
    }
    if out.url.is_none() && out.model.is_none() && out.api_key.is_none() && !out.api_key_stdin {
        return Err(AiError::InvalidArg(
            "ai model set requires at least one of --url, --model, --api-key-stdin".to_string(),
        ));
    }
    if out.api_key_stdin && out.api_key.is_some() {
        return Err(AiError::InvalidArg(
            "--api-key and --api-key-stdin cannot be combined".to_string(),
        ));
    }
    if let Some(url) = &out.url {
        validate_base_url(url)?;
    }
    if let Some(model) = &out.model {
        validate_model_name(model)?;
    }
    if let Some(key) = out.api_key.take() {
        out.api_key = Some(validate_api_key_arg(&key)?);
    }
    Ok(out)
}

fn cmd_model_show(p: &mut dyn Platform) -> i32 {
    let cfg = match Config::load(p) {
        Ok(c) => c,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };
    let source = cfg.api_key_source_label(p);
    let obj = JsonValue::object(alloc::vec![
        ("provider", cfg.provider.as_str().into()),
        ("base_url", cfg.base_url.as_str().into()),
        ("model", cfg.model.as_str().into()),
        ("api_key_source", source.into()),
    ]);
    out_str(p, &alloc::format!("{}\n", json::to_string(&obj)));
    0
}

fn save_model_fields(
    p: &mut dyn Platform,
    url: Option<&str>,
    model: Option<&str>,
    api_key: Option<&str>,
) -> Result<(String, Option<String>), AiError> {
    let home = home_dir(p);
    let cwd = p.getcwd().unwrap_or_else(|_| home.clone());
    let ai_dir = join_path(&home, ".ai");
    let cfg_path = join_path(&ai_dir, "ai.json");

    let mut map: BTreeMap<String, JsonValue> = BTreeMap::new();
    if p.file_mode(&cfg_path).is_ok() {
        let data = p.read_file(&cfg_path, 1024 * 1024).map_err(|e| {
            AiError::Config(alloc::format!(
                "cannot read config file {}: {}",
                cfg_path,
                e.message()
            ))
        })?;
        let text = core::str::from_utf8(&data).map_err(|_| {
            AiError::Config(alloc::format!("config file {} is not UTF-8", cfg_path))
        })?;
        let val = json::parse(text).map_err(|e| {
            AiError::Config(alloc::format!(
                "config file {} contains invalid JSON: {}",
                cfg_path,
                e
            ))
        })?;
        match val {
            JsonValue::Object(m) => map = m,
            _ => {
                return Err(AiError::Config(alloc::format!(
                    "config file {} top level must be a JSON object",
                    cfg_path
                )))
            }
        }
    }

    if let Some(url) = url {
        map.insert("base_url".to_string(), JsonValue::String(url.to_string()));
    }
    if let Some(model) = model {
        map.insert("model".to_string(), JsonValue::String(model.to_string()));
    }

    let key_path = if api_key.is_some() {
        let configured = map
            .get("api_key_file")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let path = match configured {
            Some(s) if !s.trim().is_empty() => normalize_path(&expand_home(&s, &home), &cwd),
            _ => join_path(&ai_dir, "key"),
        };
        let parent = parent_dir_of(&path);
        if parent != "/" {
            p.mkdirs_0700(&parent)?;
        }
        if let Some(key) = api_key {
            p.write_file_0600(&path, key.as_bytes())?;
        }
        Some(path)
    } else {
        None
    };

    p.mkdirs_0700(&ai_dir)?;
    let text = alloc::format!("{}\n", json::to_string(&JsonValue::Object(map)));
    p.write_file_0600(&cfg_path, text.as_bytes())?;
    Ok((cfg_path, key_path))
}

fn read_interactive_line(p: &mut dyn Platform, max_bytes: usize) -> Result<String, AiError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match p.read_stdin(&mut byte) {
            Ok(0) => break,
            Ok(_) => {
                if byte[0] == b'\n' {
                    break;
                }
                if byte[0] == b'\r' {
                    continue;
                }
                if buf.len() >= max_bytes {
                    return Err(AiError::InvalidArg(
                        "interactive model setup input exceeds the length limit".to_string(),
                    ));
                }
                buf.push(byte[0]);
            }
            Err(e) => {
                return Err(AiError::Io(alloc::format!(
                    "failed to read interactive model setup input: {}",
                    e.message()
                )))
            }
        }
    }
    String::from_utf8(buf).map_err(|_| {
        AiError::InvalidArg("interactive model setup input is not valid UTF-8".to_string())
    })
}

fn read_secret_interactive_line(p: &mut dyn Platform, max_bytes: usize) -> Result<String, AiError> {
    let echo_off = p.set_stdin_echo(false);
    let res = read_interactive_line(p, max_bytes);
    if echo_off {
        let _ = p.set_stdin_echo(true);
        out_str(p, "\n");
    }
    res
}

fn run_model_setup_wizard(p: &mut dyn Platform, cfg: &Config, reason: &str) -> Result<(), AiError> {
    out_str(p, &alloc::format!("AI model is not ready: {}\n", reason));
    out_str(
        p,
        "Starting interactive model configuration (press Enter to accept defaults)...\n",
    );

    let default_url = if cfg.base_url.trim().is_empty() {
        DEFAULT_BASE_URL.to_string()
    } else {
        cfg.base_url.clone()
    };
    out_str(p, &alloc::format!("Base URL [{}]: ", default_url));
    let url_in = read_interactive_line(p, 1024)?;
    let url = if url_in.trim().is_empty() {
        default_url
    } else {
        url_in.trim().to_string()
    };
    validate_base_url(&url)?;

    let default_model = if cfg.model.trim().is_empty() {
        DEFAULT_MODEL.to_string()
    } else {
        cfg.model.clone()
    };
    out_str(p, &alloc::format!("Model [{}]: ", default_model));
    let model_in = read_interactive_line(p, 256)?;
    let model = if model_in.trim().is_empty() {
        default_model
    } else {
        model_in.trim().to_string()
    };
    validate_model_name(&model)?;

    let has_existing_key = cfg.load_api_key(p).is_ok();
    if has_existing_key {
        out_str(p, "API key (leave empty to keep existing): ");
    } else {
        out_str(p, "API key: ");
    }
    let key_in = read_secret_interactive_line(p, 4096)?;
    let key_trimmed = key_in.trim();
    let key_opt = if key_trimmed.is_empty() {
        if has_existing_key {
            None
        } else {
            return Err(AiError::InvalidArg(
                "API key is required to configure the default model".to_string(),
            ));
        }
    } else {
        Some(validate_api_key_arg(key_trimmed)?)
    };

    save_model_fields(p, Some(&url), Some(&model), key_opt.as_deref())?;
    out_str(p, "AI model configuration saved.\n");
    Ok(())
}

fn ensure_model_ready(
    p: &mut dyn Platform,
    cfg: &mut Config,
    provider_override: Option<&str>,
) -> Result<(), AiError> {
    if cfg.provider == "mock" {
        return Ok(());
    }
    let mut reason: Option<String> = None;
    if let Err(e) = validate_base_url(&cfg.base_url) {
        reason = Some(e.message().to_string());
    } else if cfg.model.trim().is_empty() {
        reason = Some("default model is empty".to_string());
    } else if let Err(e) = cfg.load_api_key(p) {
        reason = Some(e.message().to_string());
    }
    let reason = match reason {
        None => return Ok(()),
        Some(r) => r,
    };

    if !p.is_stdin_tty() {
        return Err(AiError::Config(alloc::format!(
            "AI model is not configured or runnable ({}); run 'ai model set --url <https-url> --model <model> --api-key-stdin' or the interactive setup wizard to configure it",
            reason
        )));
    }

    run_model_setup_wizard(p, cfg, &reason)?;
    let mut reloaded = Config::load(p)?;
    if let Some(pr) = provider_override {
        reloaded.provider = pr.to_string();
    }
    if reloaded.provider != "mock" {
        validate_base_url(&reloaded.base_url)?;
        if reloaded.model.trim().is_empty() {
            return Err(AiError::Config("default model is empty".to_string()));
        }
        reloaded.load_api_key(p)?;
    }
    *cfg = reloaded;
    Ok(())
}

fn cmd_model_set(args: &[String], p: &mut dyn Platform) -> i32 {
    let mut parsed = match parse_model_args(args) {
        Ok(v) => v,
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };
    if parsed.api_key_stdin {
        match read_secret_interactive_line(p, 4096)
            .and_then(|line| validate_api_key_arg(line.trim()))
        {
            Ok(key) => parsed.api_key = Some(key),
            Err(e) => {
                err_str(p, &alloc::format!("ai: {}\n", e.message()));
                return e.exit_code();
            }
        }
    }

    match save_model_fields(
        p,
        parsed.url.as_deref(),
        parsed.model.as_deref(),
        parsed.api_key.as_deref(),
    ) {
        Ok((cfg_path, key_path)) => {
            out_str(
                p,
                &alloc::format!("ai: model configuration saved to {}\n", cfg_path),
            );
            if let Some(kp) = key_path {
                out_str(p, &alloc::format!("ai: API key saved to {} (0600)\n", kp));
            }
            0
        }
        Err(e) => {
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            e.exit_code()
        }
    }
}

fn cmd_model(args: &[String], p: &mut dyn Platform) -> i32 {
    if args.is_empty() {
        return cmd_model_show(p);
    }
    match args[0].as_str() {
        "show" => {
            if args.len() > 1 {
                err_str(p, "ai: usage: ai model [show]\n");
                return 2;
            }
            cmd_model_show(p)
        }
        "set" => cmd_model_set(&args[1..], p),
        "-h" | "--help" | "help" => {
            out_str(p, USAGE);
            0
        }
        _ if args[0].starts_with('-') => cmd_model_set(args, p),
        other => {
            err_str(
                p,
                &alloc::format!("ai: unknown model subcommand {}\n{}", other, USAGE),
            );
            2
        }
    }
}

/// CLI main entry point, shared by both EwokOS/Linux `main` functions.
///
/// `args` may be `argv[1..]` (first element is the subcommand) or the full `argv` (first element is the executable path);
/// both are detected automatically. Returns the process exit code (0/2/3) without calling `exit`.
pub fn ai_cli_run(mut args: Vec<String>, p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32 {
    if !args.is_empty() {
        let known = |s: &str| {
            matches!(
                s,
                "ask" | "chat" | "session" | "model" | "config" | "-h" | "--help" | "help"
            )
        };
        let first_known = known(args[0].as_str());
        if !first_known {
            // argv[0] may be the executable path ("/bin/ai") or the bare program
            // name ("ai"). Strip it even when it is the only argument, so a bare
            // `ai` prints usage instead of reporting "/bin/ai" as an unknown
            // subcommand (and `ai <unknown>` names the real subcommand).
            let path_like = args[0].contains('/') || args[0].contains('\\') || args[0] == "ai";
            if path_like || (args.len() > 1 && known(args[1].as_str())) {
                args.remove(0);
            }
        }
    }

    if args.is_empty() {
        err_str(p, USAGE);
        return 2;
    }

    match args[0].as_str() {
        "ask" => cmd_ask(&args[1..], p, h),
        "chat" => cmd_chat(&args[1..], p, h),
        "session" => cmd_session(&args[1..], p),
        "model" => cmd_model(&args[1..], p),
        "config" => {
            if args.len() > 1 {
                err_str(p, "ai: config does not accept extra arguments\n");
                return 2;
            }
            cmd_config(p)
        }
        "-h" | "--help" | "help" => {
            out_str(p, USAGE);
            0
        }
        other => {
            err_str(
                p,
                &alloc::format!("ai: unknown subcommand {}\n{}", other, USAGE),
            );
            2
        }
    }
}
