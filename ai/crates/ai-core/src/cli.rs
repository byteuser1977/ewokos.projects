//! CLI entry point `ai_cli_run` (shared by both platforms' `main`; contract in §4.4).

use crate::agent::{AgentLoop, StopReason};
use crate::config::Config;
use crate::context::Context;
use crate::http::HttpClient;
use crate::json::{self, JsonValue};
use crate::llm::{redact_secret, MockAdapter, LlmAdapter};
use crate::llm::openai::OpenAiAdapter;
use crate::pathutil::{home_dir, is_valid_session_id, join_path};
use crate::platform::Platform;
use crate::session::{Session, SessionEvent};
use crate::types::{AgentOptions, AiError};
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const SHELL_CMD_MARKER: &str = "@@EWOK_AI_CMD@@";
pub const MAX_STDIN_PROMPT_BYTES: usize = 1024 * 1024;

const USAGE: &str = "\
Usage:
  ai ask [--mode shell] [--session ID] [--provider P] [prompt]
  ai chat [--session ID] [--provider P]
  ai session list
  ai session show <ID>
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
        ("prompt_summary", ps.into()),
        ("proposal", proposal_json),
        ("error", error_json),
    ]);
    let line = alloc::format!("{}\n", json::to_string(&obj));

    let mkdir_res = p.mkdirs_0700(&dir);
    let write_res = p.append_file_0600(&path, line.as_bytes());
    if mkdir_res.is_err() || write_res.is_err() {
        err_str(p, "ai: warning: failed to write audit log audit.jsonl\n");
    }
}

fn write_config_warnings_audit(
    p: &mut dyn Platform,
    session_id: &str,
    cfg: &Config,
) {
    if cfg.warnings.is_empty() {
        return;
    }
    let joined = cfg.warnings.join(" | ");
    write_audit(
        p,
        session_id,
        cfg,
        "",
        None,
        Some(&alloc::format!("config warning: {}", joined)),
        "",
    );
}

struct ParsedFlags {
    session: Option<String>,
    provider: Option<String>,
    mode_shell: bool,
    prompt: Option<String>,
}

fn flag_value<'a>(args: &'a [String], i: &mut usize, name: &str) -> Result<String, AiError> {
    let arg = &args[*i];
    let prefix_eq = alloc::format!("{}=", name);
    if let Some(v) = arg.strip_prefix(&prefix_eq) {
        return Ok(v.to_string());
    }
    if arg == name {
        if *i + 1 >= args.len() {
            return Err(AiError::InvalidArg(alloc::format!("argument {} is missing a value", name)));
        }
        *i += 1;
        return Ok(args[*i].clone());
    }
    Err(AiError::InvalidArg(alloc::format!("unknown argument {}", arg)))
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
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--mode" || a.starts_with("--mode=") {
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
    };
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--session" || a.starts_with("--session=") {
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

fn make_adapter(
    cfg: &Config,
    key: &str,
    session: &Session,
) -> Box<dyn LlmAdapter> {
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

    let session_id = flags.session.clone().unwrap_or_else(|| "default".to_string());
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
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                None,
                Some(e.message()),
                "",
            );
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };

    write_config_warnings_audit(p, &session_id, &cfg);

    let (key, _) = match cfg.load_api_key(p) {
        Ok(v) => v,
        Err(e) => {
            write_audit(
                p,
                &session_id,
                &cfg,
                &prompt_summary,
                None,
                Some(e.message()),
                "",
            );
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
            return e.exit_code();
        }
    };

    let ctx = build_context(&cfg, p);
    let mut adapter = make_adapter(&cfg, &key, &session);
    let agent = AgentLoop::new(agent_options(&cfg));

    match agent.run(&ctx, p, h, adapter.as_mut(), &mut session, &prompt) {
        Ok(outcome) => {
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
                    .trim_end_matches(|c: char| c == '\n' || c == '\r')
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
                let body = outcome.answer.trim_end_matches(|c: char| c == '\n' || c == '\r');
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

fn handle_chat_line(
    line: &str,
    cfg: &Config,
    ctx: &Context,
    agent: &AgentLoop,
    adapter: &mut dyn LlmAdapter,
    session: &mut Session,
    key: &str,
    p: &mut dyn Platform,
    h: &mut dyn HttpClient,
) -> Option<i32> {
    // Return value: Some(code) means the REPL exits immediately; None means continue to the next round
    let trimmed = line.trim();
    if trimmed == "exit" || trimmed == "quit" {
        return Some(0);
    }
    if trimmed.is_empty() {
        return None;
    }

    let prompt_summary = summarize(trimmed, 200);
    match agent.run(ctx, p, h, adapter, session, trimmed) {
        Ok(outcome) => {
            let body = outcome.answer.trim_end_matches(|c: char| c == '\n' || c == '\r');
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
            let msg = redact_secret(e.message(), key);
            write_audit(
                p,
                &session.id,
                cfg,
                &prompt_summary,
                None,
                Some(&msg),
                key,
            );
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
    let session_id = flags.session.clone().unwrap_or_else(|| "default".to_string());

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
            write_audit(p, &session_id, &cfg, "", None, Some(e.message()), "");
            err_str(p, &alloc::format!("ai: {}\n", e.message()));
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
                &key,
                p,
                h,
            ) {
                return code;
            }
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
                    &key,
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
                err_str(p, &alloc::format!("ai: failed to read stdin {}\n", e.message()));
                return e.exit_code();
            }
        }
    }

    0
}

fn cmd_session(args: &[String], p: &mut dyn Platform) -> i32 {
    if args.is_empty() {
        err_str(p, &alloc::format!("ai: missing session subcommand\n{}", USAGE));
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
                            &alloc::format!("ai: warning: failed to read session {}: {}\n", stem, e.message()),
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
                                    tc.id, tc.name, tc.arguments
                                ),
                            );
                        }
                    }
                    SessionEvent::ToolResult {
                        ts,
                        name,
                        content,
                        ..
                    } => {
                        out_str(
                            p,
                            &alloc::format!("tool[{}] [{}]: {}\n", name, ts, content),
                        );
                    }
                }
            }
            0
        }
        _ => {
            err_str(p, &alloc::format!("ai: unknown session subcommand {}\n", args[0]));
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

/// CLI main entry point, shared by both EwokOS/Linux `main` functions.
///
/// `args` may be `argv[1..]` (first element is the subcommand) or the full `argv` (first element is the executable path);
/// both are detected automatically. Returns the process exit code (0/2/3) without calling `exit`.
pub fn ai_cli_run(mut args: Vec<String>, p: &mut dyn Platform, h: &mut dyn HttpClient) -> i32 {
    if !args.is_empty() {
        let first_known = matches!(
            args[0].as_str(),
            "ask" | "chat" | "session" | "config" | "-h" | "--help" | "help"
        );
        if !first_known {
            if args.len() > 1
                && matches!(
                    args[1].as_str(),
                    "ask" | "chat" | "session" | "config" | "-h" | "--help" | "help"
                )
            {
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
            err_str(p, &alloc::format!("ai: unknown subcommand {}\n{}", other, USAGE));
            2
        }
    }
}
