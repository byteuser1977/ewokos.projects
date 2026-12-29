//! Tests corresponding to §8.8 Host assertions 1-9 (assertion 10 belongs to the M2 C adapter-layer stub test; Rust-side auxiliary tests are in tests_contract.rs).

use crate::agent::{AgentLoop, StopReason};
use crate::cli::{ai_cli_run, SHELL_CMD_MARKER};
use crate::config::Config;
use crate::context::Context;
use crate::platform::Platform;
use crate::json::{self, JsonValue};
use crate::session::{derive_messages, Session, SessionEvent, SESSION_TRIM_TARGET_BYTES};
use crate::testutil::{MemPlatform, MockHttp};
use crate::tools::guards::{check_read_path, check_shell_command};
use crate::tools::ToolPolicy;
use crate::types::AgentOptions;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub fn sargs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

pub fn run_cli(p: &mut MemPlatform, h: &mut MockHttp, items: &[&str]) -> i32 {
    ai_cli_run(sargs(items), p, h)
}

pub fn sse_simple_content(text: &str) -> String {
    let c1 = json::to_string(&JsonValue::object(alloc::vec![(
        "choices",
        JsonValue::Array(alloc::vec![JsonValue::object(alloc::vec![(
            "delta",
            JsonValue::object(alloc::vec![("content", text.into())]),
        )])]),
    )]));
    alloc::format!("data: {}\n\ndata: [DONE]\n\n", c1)
}

// ---------------- Host 1 ----------------

#[test]
fn host_1_mock_shell_mode_marker_last_line() {
    let mut p = MemPlatform::new();
    let mut h = MockHttp::new();

    let code = run_cli(
        &mut p,
        &mut h,
        &["ask", "--provider", "mock", "--mode", "shell", "List files in the current directory"],
    );
    assert_eq!(code, 0, "stderr={}", p.stderr_str());
    let out = p.stdout_str();
    let trimmed_end = out.trim_end_matches('\n');
    let lines: Vec<&str> = trimmed_end.split('\n').collect();
    assert!(
        lines.len() >= 2,
        "explanation text should come before the marker line, actual output: {:?}",
        out
    );
    assert_eq!(lines[lines.len() - 1], "@@EWOK_AI_CMD@@ls");
    assert!(!lines[..lines.len() - 1].join("\n").trim().is_empty());
    assert!(h.requests.is_empty(), "mock provider must not call HttpClient");

    // English "list" (case-insensitive) also proposes ls
    let mut p2 = MemPlatform::new();
    let mut h2 = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p2,
            &mut h2,
            &["ask", "--provider=mock", "--mode=shell", "Please LIST files"],
        ),
        0
    );
    let out2 = p2.stdout_str();
    assert_eq!(
        out2.trim_end_matches('\n').split('\n').last().unwrap(),
        "@@EWOK_AI_CMD@@ls"
    );

    // The plan-mandated CJK keyword (written with Unicode escapes) also proposes ls
    let mut p2b = MemPlatform::new();
    let mut h2b = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p2b,
            &mut h2b,
            &[
                "ask",
                "--provider",
                "mock",
                "--mode",
                "shell",
                "\u{5217}\u{51fa} files",
            ],
        ),
        0
    );
    let out2b = p2b.stdout_str();
    assert_eq!(
        out2b.trim_end_matches('\n').split('\n').last().unwrap(),
        "@@EWOK_AI_CMD@@ls"
    );

    // Plain-text answer exits 0 with no marker line
    let mut p3 = MemPlatform::new();
    let mut h3 = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p3,
            &mut h3,
            &["ask", "--provider", "mock", "--mode", "shell", "Hello"],
        ),
        0
    );
    let out3 = p3.stdout_str();
    assert!(out3.contains("MOCK_OK"));
    assert!(!out3.contains(SHELL_CMD_MARKER));

    // Non-shell mode outputs the full answer and does not force a marker line
    let mut p4 = MemPlatform::new();
    let mut h4 = MockHttp::new();
    assert_eq!(
        run_cli(&mut p4, &mut h4, &["ask", "--provider", "mock", "List files"]),
        0
    );
    assert!(!p4.stdout_str().contains(SHELL_CMD_MARKER));
}

// ---------------- Host 2 ----------------

#[test]
fn host_2_agent_exceeds_max_steps_stops() {
    // Through CLI + OpenAI SSE, continuously return read-only tool calls to verify it stops after max_steps=4 and never loops infinitely
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-steps-test");
    p.set_file("/tmp/a.txt", "abc", 0o600);
    let mut h = MockHttp::new();
    for _ in 0..12 {
        let payload = JsonValue::object(alloc::vec![(
            "choices",
            JsonValue::Array(alloc::vec![JsonValue::object(alloc::vec![
                (
                    "delta",
                    JsonValue::object(alloc::vec![(
                        "tool_calls",
                        JsonValue::Array(alloc::vec![JsonValue::object(alloc::vec![
                            ("index", 0.into()),
                            ("id", "call_loop".into()),
                            (
                                "function",
                                JsonValue::object(alloc::vec![
                                    ("name", "read_file".into()),
                                    ("arguments", "{\"path\":\"/tmp/a.txt\"}".into()),
                                ]),
                            ),
                        ])]),
                    )]),
                ),
                ("finish_reason", "tool_calls".into()),
            ])]),
        )]);
        let sse = alloc::format!("data: {}\n\ndata: [DONE]\n\n", json::to_string(&payload));
        h.push_sse(&sse);
    }

    let code = run_cli(
        &mut p,
        &mut h,
        &["ask", "--mode", "shell", "--session", "steps", "loop read"],
    );
    assert_eq!(code, 0, "stderr={}", p.stderr_str());
    assert_eq!(h.requests.len(), 4, "LLM must be called exactly max_steps=4 times before stopping");
    let out = p.stdout_str();
    assert!(out.contains("max_steps=4") || out.contains("maximum step"));
    assert!(!out.contains(SHELL_CMD_MARKER), "a loop that exceeds the limit must not produce a command proposal marker");

    // Direct unit test of AgentLoop stop_reason
    let mut p2 = MemPlatform::new();
    let mut h2 = MockHttp::new();
    for _ in 0..4 {
        let payload = JsonValue::object(alloc::vec![(
            "choices",
            JsonValue::Array(alloc::vec![JsonValue::object(alloc::vec![(
                "delta",
                JsonValue::object(alloc::vec![(
                    "tool_calls",
                    JsonValue::Array(alloc::vec![JsonValue::object(alloc::vec![
                        ("index", 0.into()),
                        ("id", "c1".into()),
                        (
                            "function",
                            JsonValue::object(alloc::vec![
                                ("name", "glob".into()),
                                ("arguments", "{\"pattern\":\"*\"}".into()),
                            ]),
                        ),
                    ])]),
                )]),
            )])]),
        )]);
        h2.push_sse(&alloc::format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json::to_string(&payload)
        ));
    }
    let cfg = Config {
        provider: "deepseek".to_string(),
        ..Config::default()
    };
    let ctx = Context::with_base_bundle(cfg, "/tmp".to_string(), String::new());
    let mut sess = Session::open(&mut p2, "/tmp/sessions", "s2").unwrap();
    let mut adapter = crate::llm::openai::OpenAiAdapter {
        base_url: "https://api.deepseek.com/v1".to_string(),
        api_key: "k".to_string(),
        model: "m".to_string(),
        timeout_ms: 30000,
    };
    let agent = AgentLoop::new(AgentOptions {
        max_steps: 4,
        max_tokens: 512,
        temperature: 0.0,
    });
    let outcome = agent
        .run(
            &ctx,
            &mut p2,
            &mut h2,
            &mut adapter,
            &mut sess,
            "loop",
        )
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::MaxSteps);
    assert!(outcome.proposal.is_none());
    assert_eq!(outcome.steps, 4);
}

// ---------------- Host 3 ----------------

#[test]
fn host_3_malformed_json_truncated_sse_deep_nesting() {
    // Malformed JSON, leading zeros, trailing garbage, and depth > 64 all return Err without panicking
    for bad in [
        "",
        "{",
        "[1,",
        "{\"a\":}",
        "{'a':1}",
        "01",
        "1.2.3",
        "NaN",
        "Infinity",
        "tru",
        "nul",
        "true false",
        "{\"a\":1}garbage",
        "\"unterminated",
        "\"bad\\q\"",
    ] {
        assert!(json::parse(bad).is_err(), "malformed JSON should be rejected: {:?}", bad);
    }
    let deep_ok = alloc::format!("{}0{}", "[".repeat(64), "]".repeat(64));
    assert!(json::parse(&deep_ok).is_ok());
    let deep_bad = alloc::format!("{}0{}", "[".repeat(65), "]".repeat(65));
    assert!(json::parse(&deep_bad).is_err());

    let key = "sk-supersecret-key-12345";
    let trunc_cases: Vec<Vec<u8>> = alloc::vec![
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hel".to_vec(), // no [DONE] and half-line JSON
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n".to_vec(), // complete event but no [DONE]
        b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE".to_vec(), // truncated [DONE]
        b"data: {not-json}\n\ndata: [DONE]\n\n".to_vec(), // invalid JSON event
        alloc::format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
            key
        )
        .into_bytes(), // truncated and carrying key content; the error must never leak the key
    ];

    for chunks in trunc_cases {
        let mut p = MemPlatform::new();
        p.set_env("EWOK_AI_API_KEY", key);
        let mut h = MockHttp::new();
        h.push_chunks(200, 0, alloc::vec![chunks]);
        let code = run_cli(
            &mut p,
            &mut h,
            &["ask", "--provider", "deepseek", "--mode", "shell", "hi"],
        );
        assert_eq!(code, 3, "truncated/malformed SSE must exit 3, stdout={}", p.stdout_str());
        assert!(!p.stdout_str().contains(key));
        assert!(!p.stderr_str().contains(key));
        assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));
        let audit = p
            .file_str("/home/root/.ai/audit.jsonl")
            .unwrap_or_default();
        assert!(!audit.contains(key), "the audit log must not contain the key");
    }
}

// ---------------- Host 4 ----------------

#[test]
fn host_4_key_file_permissions_enforced() {
    for bad_mode in [0o644u32, 0o666, 0o640, 0o604, 0o620, 0o601] {
        let mut p = MemPlatform::new();
        p.set_file("/home/root/.ai/key", "sk-file-secret-777\n", bad_mode);
        let mut h = MockHttp::new();
        h.push_sse(&sse_simple_content("OK"));
        let code = run_cli(&mut p, &mut h, &["ask", "--provider", "deepseek", "hi"]);
        assert_eq!(code, 2, "permissions {:o} must exit 2", bad_mode);
        assert!(h.requests.is_empty(), "when permissions are insecure, never send a request carrying the key");
        assert!(!p.stdout_str().contains("sk-file-secret-777"));
        assert!(!p.stderr_str().contains("sk-file-secret-777"));
    }

    for good_mode in [0o600u32, 0o400] {
        let mut p = MemPlatform::new();
        p.set_file("/home/root/.ai/key", "sk-file-secret-777\n", good_mode);
        let mut h = MockHttp::new();
        h.push_sse(&sse_simple_content("file key ok"));
        let code = run_cli(&mut p, &mut h, &["ask", "hi"]);
        assert_eq!(code, 0, "permissions {:o} should pass, stderr={}", good_mode, p.stderr_str());
        assert_eq!(h.requests.len(), 1);
        let auth = &h.requests[0].headers[1];
        assert_eq!(auth.0, "Authorization");
        assert_eq!(auth.1, "Bearer sk-file-secret-777");
    }

    // No key file and no environment variable -> exit 2
    let mut p_missing = MemPlatform::new();
    let mut h_missing = MockHttp::new();
    assert_eq!(
        run_cli(&mut p_missing, &mut h_missing, &["ask", "hi"]),
        2
    );
    assert!(h_missing.requests.is_empty());

    // Key file missing, but the permission test path sets a custom api_key_file
    let mut p_custom = MemPlatform::new();
    p_custom.set_file("/tmp/mykey", "sk-custom", 0o644);
    p_custom.set_file(
        "/tmp/ai.json",
        "{\"api_key_file\":\"/tmp/mykey\"}",
        0o600,
    );
    p_custom.set_file("/home/root/.ai/ai.json", "{\"api_key_file\":\"/tmp/mykey\"}", 0o600);
    let mut h_custom = MockHttp::new();
    assert_eq!(
        run_cli(&mut p_custom, &mut h_custom, &["ask", "hi"]),
        2
    );
}

// ---------------- Host 5 ----------------

#[test]
fn host_5_read_file_guard_denies_protected_and_escape() {
    let mut p = MemPlatform::new();
    p.set_file("/home/root/.ai/key", "TOP_SECRET", 0o600);
    p.set_file("/home/root/.ai/sessions/s1.jsonl", "session data", 0o600);
    p.set_file("/home/root/.ai/audit.jsonl", "audit data", 0o600);
    p.set_file("/tmp/ok.txt", "allowed content", 0o600);
    p.set_file("/tmpfoo/escape.txt", "escaped content", 0o600);
    p.set_file("/etc/passwd", "root:x:0:0", 0o644);

    let cfg = Config::load(&p).unwrap();
    assert!(cfg.allowed_roots.contains(&"/tmp".to_string()));
    let ctx = Context::with_base_bundle(cfg, p.getcwd().unwrap(), "/bin".to_string());
    let policy = ToolPolicy::from(&ctx.config);

    fn run_read(
        ctx: &Context,
        p: &mut MemPlatform,
        policy: &ToolPolicy,
        path: &str,
    ) -> crate::tools::ToolOutput {
        let args = JsonValue::object(alloc::vec![("path", path.into())]);
        ctx.tools.execute_pipeline("read_file", &args, p, policy)
    }

    // deny_read_paths hit (real absolute path / cwd-relative path; directly assert the guard rejects rather than file-not-found)
    for denied in [
        "/home/root/.ai/key",
        "./.ai/key",
        "/home/root/.ai/./key",
        "/home/root/.ai/sessions/s1.jsonl",
        "/home/root/.ai/sessions",
        "/home/root/.ai/audit.jsonl",
    ] {
        assert!(
            check_read_path(denied, &p, &policy.allowed_roots, &policy.deny_read_paths).is_err(),
            "check_read_path must reject {} directly",
            denied
        );
        let out = run_read(&ctx, &mut p, &policy, denied);
        assert!(out.is_error, "{} must be rejected by deny_read_paths", denied);
        assert!(
            out.content.contains("guardrail"),
            "the rejection reason for {} must be the path guardrail rather than ENOENT, actual: {}",
            denied,
            out.content
        );
        assert!(!out.content.contains("TOP_SECRET"));
        assert!(!out.content.contains("session data"));
    }

    // /tmpfoo escapes the allowed_roots=/tmp segment boundary
    let out_escape = run_read(&ctx, &mut p, &policy, "/tmpfoo/escape.txt");
    assert!(out_escape.is_error, "/tmpfoo must not be allowed by allowed_roots=/tmp");
    assert!(!out_escape.content.contains("escaped content"));

    // Lexical `..` escape
    let out_dotdot = run_read(&ctx, &mut p, &policy, "/tmp/../etc/passwd");
    assert!(out_dotdot.is_error, "/tmp/../etc/passwd must be rejected after normalization because it is out of bounds");

    // Normal paths are allowed to be read
    let out_ok = run_read(&ctx, &mut p, &policy, "/tmp/ok.txt");
    assert!(!out_ok.is_error, "normal file should be readable: {}", out_ok.content);
    assert_eq!(out_ok.content, "allowed content");

    // Relative paths are based on cwd
    p.cwd = "/tmp".to_string();
    let out_rel = run_read(&ctx, &mut p, &policy, "./ok.txt");
    assert!(!out_rel.is_error && out_rel.content == "allowed content");
    let out_rel_escape = run_read(&ctx, &mut p, &policy, "../tmpfoo/escape.txt");
    assert!(out_rel_escape.is_error);

    // Empty allowed_roots rejects all reads
    let mut empty_policy = policy.clone();
    empty_policy.allowed_roots = Vec::new();
    let args = JsonValue::object(alloc::vec![("path", "/tmp/ok.txt".into())]);
    let out_empty = ctx.tools.execute_pipeline("read_file", &args, &mut p, &empty_policy);
    assert!(out_empty.is_error, "empty allowed_roots must reject all reads");

    // deny_read_paths takes precedence over allowed_roots `/`
    assert!(check_read_path(
        "/home/root/.ai/key",
        &p,
        &["/".to_string()],
        &policy.deny_read_paths
    )
    .is_err());
    assert_eq!(
        check_read_path("/tmp/ok.txt", &p, &["/tmp".to_string()], &[]).unwrap(),
        "/tmp/ok.txt"
    );
}

// ---------------- Host 6 ----------------

#[test]
fn host_6_session_jsonl_tail_repair_and_trim() {
    let mut p = MemPlatform::new();
    let dir = "/home/root/.ai/sessions";
    let path = format!("{}/repair.jsonl", dir);

    let e1 = SessionEvent::User {
        ts: 10,
        text: "first entry".to_string(),
    };
    let e2 = SessionEvent::Assistant {
        ts: 11,
        content: "reply \"ok\"\nsecond line".to_string(),
        reasoning: "thinking".to_string(),
        tool_calls: Vec::new(),
    };
    let good = alloc::format!("{}{}", e1.to_jsonl_line(), e2.to_jsonl_line());

    // 1) Incomplete trailing line with no newline -> automatically truncate at the last valid newline
    p.set_file(&path, &alloc::format!("{}{{\"type\":\"user\",\"ts\":12,\"te", good), 0o600);
    let s1 = Session::open(&mut p, dir, "repair").unwrap();
    assert!(s1.repaired_on_open);
    assert_eq!(s1.events.len(), 2);
    let after_bytes = p.files.get(&path).unwrap().clone();
    assert_eq!(after_bytes, good.as_bytes());
    let before_msgs = s1.derive_messages();
    drop(s1);

    // After reopening, derive_messages is identical and the file no longer changes
    let s2 = Session::open(&mut p, dir, "repair").unwrap();
    assert!(!s2.repaired_on_open);
    assert_eq!(before_msgs, s2.derive_messages());
    assert_eq!(derive_messages(&s2.events), s2.derive_messages());
    assert_eq!(p.files.get(&path).unwrap(), &after_bytes);

    // 2) Trailing line ends with a newline but has incomplete JSON -> also truncate
    let bad_nl = alloc::format!("{}{{\"broken\":\n", good);
    p.set_file(&path, &bad_nl, 0o600);
    let s3 = Session::open(&mut p, dir, "repair").unwrap();
    assert!(s3.repaired_on_open);
    assert_eq!(s3.events.len(), 2);
    assert_eq!(s3.derive_messages(), before_msgs);

    // 3) Opening over 256 KiB trims to <=192 KiB and keeps the newest events
    let big_path = format!("{}/big.jsonl", dir);
    let mut big_raw = String::new();
    for i in 0..300u32 {
        let ev = SessionEvent::User {
            ts: 1000 + i as u64,
            text: alloc::format!("event {} {}", i, "x".repeat(1024)),
        };
        big_raw.push_str(&ev.to_jsonl_line());
    }
    assert!(big_raw.len() > 256 * 1024);
    p.set_file(&big_path, &big_raw, 0o600);
    let sb = Session::open(&mut p, dir, "big").unwrap();
    assert!(sb.trimmed_on_open);
    let on_disk = p.files.get(&big_path).unwrap();
    assert!(
        on_disk.len() <= SESSION_TRIM_TARGET_BYTES,
        "size after trimming {} must be <= 192 KiB ({})",
        on_disk.len(),
        SESSION_TRIM_TARGET_BYTES
    );
    assert!(on_disk.len() > 0 && !sb.events.is_empty());
    // The newest event is retained
    let last_text = match sb.events.last().unwrap() {
        SessionEvent::User { text, .. } => text.clone(),
        _ => panic!("the last event should be a user event"),
    };
    assert!(last_text.starts_with("event 299 "));
    // Reopening is consistent
    let sb_reopen = Session::open(&mut p, dir, "big").unwrap();
    assert_eq!(sb.derive_messages(), sb_reopen.derive_messages());

    // 4) Exceeding 256 KiB during append triggers trimming (each trigger trims to <=192 KiB; between triggers it stays <=256 KiB)
    let mut sa = Session::open(&mut p, dir, "append-trim").unwrap();
    let mut prev_len = 0usize;
    let mut saw_trim = false;
    for i in 0..400u32 {
        sa.append(
            &mut p,
            SessionEvent::User {
                ts: i as u64,
                text: alloc::format!("row-{}-{}", i, "y".repeat(1500)),
            },
        )
        .unwrap();
        let cur_len = p.files.get(&sa.path).unwrap().len();
        assert!(cur_len <= crate::session::SESSION_MAX_BYTES);
        if cur_len < prev_len {
            saw_trim = true;
            assert!(cur_len <= SESSION_TRIM_TARGET_BYTES, "after trimming is triggered, {} must be <= 192 KiB", cur_len);
        }
        prev_len = cur_len;
    }
    assert!(saw_trim && sa.events.len() < 400 && !sa.events.is_empty());
    let s_reopen = Session::open(&mut p, dir, "append-trim").unwrap();
    assert_eq!(sa.derive_messages(), s_reopen.derive_messages());
}

// ---------------- Host 7 ----------------

#[test]
fn host_7_shell_guard_deny_rules() {
    let denies = crate::tools::guards::default_deny_commands();
    let disabled: Vec<String> = alloc::vec!["write_file".to_string()];

    for bad in [
        "cd /tmp && ls",
        "ls && pwd",
        "/sbin/reboot",
        "reboot",
        "ls; reboot",
        "echo x | reboot",
        "echo x | /usr/sbin/halt",
        "/usr/bin/sudo ls",
        "poweroff",
        "shutdown -h now",
        "ls; umount /mnt",
        "mount /dev/sda1 /mnt",
        "mkfs.ext4 /dev/sda",
        "/sbin/mkfs.vfat /dev/sda1",
        "passwd root",
        "su -",
        "ls\nreboot",
        "ls\reboot",
        "rm -rf /",
        "rm -r /tmp/foo",
        "rm -fr /home",
        "rm -Rf -- /",
        "rm --recursive /data",
        "dd if=/dev/zero of=/dev/sda",
        "FOO=1 reboot",
        "PATH=/sbin sudo ls",
    ] {
        assert!(
            check_shell_command(bad, &denies, &disabled).is_err(),
            "guardrail should reject: {:?}",
            bad
        );
    }

    // The error message for && must explicitly suggest using ; instead
    let err_and = check_shell_command("cd /tmp && ls", &denies, &disabled).unwrap_err();
    assert!(err_and.message().contains(';') && err_and.message().contains("&&"));

    // Valid/non-matching commands pass the guard (note the shell tool still only proposes and never executes)
    for ok in [
        "ls",
        "cd /tmp",
        "cd /tmp; ls",
        "echo 'a;reboot'",
        "echo \"x|reboot\"",
        "rm file.txt",
        "rm -f /tmp/old.log",
        "dd if=/dev/zero bs=1024 count=1",
        &"a".repeat(1024),
    ] {
        assert!(
            check_shell_command(ok, &denies, &disabled).is_ok(),
            "should not falsely reject: {:?}",
            ok
        );
    }
    assert!(check_shell_command(&"a".repeat(1025), &denies, &disabled).is_err());
}

#[test]
fn shell_guard_cmain_aligned_bypass_and_fail_closed() {
    let denies = crate::tools::guards::default_deny_commands();
    // shell.c splits ';' outside double quotes even when preceded by '\\' or inside single quotes.
    assert!(check_shell_command("\\;reboot", &denies, &[]).is_err());
    assert!(check_shell_command("' ; reboot ; '", &denies, &[]).is_err());
    assert!(check_shell_command("\\;dd of=/tmp/x", &denies, &[]).is_err());
    assert!(check_shell_command("echo\u{0000};reboot", &denies, &[]).is_err());
    assert!(check_shell_command("echo\u{001b}[2J", &denies, &[]).is_err());
    let disabled: Vec<String> = alloc::vec!["write_file".to_string()];

    let must_deny = [
        // Required deny cases
        "@reboot",
        " @reboot",
        "@sudo ls",
        "@rm -rf /tmp/x",
        "@ dd of=/dev/sda",
        "echo x \\| rm -rf /tmp/x",
        "echo \"x\\\" | rm -rf /tmp/x\"",
        "echo 'x| rm -rf /tmp/x'",
        "rm \\-rf /tmp/x",
        "rm \"\"-rf /tmp/x",
        "rm -r \"\"/tmp/x",
        "dd \"\"of=/dev/sda",
        "dd \\of=/dev/sda",
        "FOO=1",
        "reboot",
        // Additional same-parser / fail-closed adversarial cases
        "@echo ok | rm -rf /",
        "; ; FOO=1",
        "FOO=\"a b\"",
        "FOO=1 \"\"",
        "\"\"",
        "\"\" ls",
        "/",
        "//",
        "\\reboot",
        "\\sudo ls",
        "reboot > /dev/null",
        "reboot > /tmp/log",
        "ls | rm -rf /tmp",
        "echo \"ok\" | dd of=/dev/sda",
        "echo 'a;b' | mkfs.ext4 /dev/sda",
        "ls > reboot",
        "echo x > /tmp/out",
        "echo x >> /etc/passwd",
        "cat < /etc/passwd",
        "echo x '> /etc/passwd'",
    ];
    for bad in must_deny {
        assert!(
            check_shell_command(bad, &denies, &disabled).is_err(),
            "guardrail should reject: {:?}",
            bad
        );
    }

    let must_allow = [
        // Required allow cases
        "ls",
        "ls -la /tmp",
        "cd /tmp; ls",
        "echo \"a|b\"",
        "echo 'hello;world'",
        "rm -rf ./relative_dir",
        "FOO=1 ls",
        // Other allows aligned with shell.c semantics (only the part before redirection is the command body; an empty segment after @ is a no-op in the shell)
        "# comment",
        "@",
        "@&",
        "@@reboot", // exec_segment strips only one @, so argv[0] is literally @reboot and is not executed as reboot
        "echo \"a>b\"",
        "echo café",
        "FOO=1 BAR=\"x y\" ls -la",
        "ls -la",
    ];
    for ok in must_allow {
        assert!(
            check_shell_command(ok, &denies, &disabled).is_ok(),
            "should not falsely reject: {:?}",
            ok
        );
    }

    // ARG_MAX=64 boundary: first 63 are environment variables and the 64th is reboot -> reject; if reboot is the 65th it is not passed to main,
    // but after pure assignment tokens are skipped, tokens is empty -> still rejected as fail-closed.
    let sixty_four_tokens = alloc::format!("{} reboot", alloc::vec!["FOO=1"; 63].join(" "));
    assert!(check_shell_command(&sixty_four_tokens, &denies, &disabled).is_err());
    let sixty_five_tokens = alloc::format!("{} reboot", alloc::vec!["FOO=1"; 64].join(" "));
    assert!(check_shell_command(&sixty_five_tokens, &denies, &disabled).is_err());
    // From the 65th onward nothing enters argv: after the first 63 env vars, the 64th is the normal command ls and the 65th is just an extra argument
    let capped_ok = alloc::format!("ls {}", alloc::vec!["a"; 64].join(" "));
    assert!(check_shell_command(&capped_ok, &denies, &disabled).is_ok());
}

// ---------------- Host 8 ----------------

#[test]
fn host_8_config_merge_five_sources_and_allowed_roots() {
    let mut p = MemPlatform::new();
    p.set_env("HOME", "/home/misa");

    // Built-in defaults < /etc/ai/ai.json < /etc/ai/policy.json < $HOME/.ai/ai.json < $HOME/.ai/policy.json
    p.set_file(
        "/etc/ai/ai.json",
        r#"{
            "provider": "openai",
            "base_url": "https://etc-ai.example/v1",
            "model": "etc-model",
            "timeout_ms": 10001,
            "max_steps": 6,
            "temperature": 0.1,
            "max_tokens": 100,
            "require_confirmation": false,
            "allowed_roots": ["/etc/allowed", "$HOME/base", "/tmp"],
            "deny_read_paths": ["$HOME/secret1"],
            "disabled_tools": ["tool_a"]
        }"#,
        0o644,
    );
    p.set_file(
        "/etc/ai/policy.json",
        r#"{
            "timeout_ms": 10002,
            "max_steps": 7,
            "model": "etc-policy-model",
            "require_confirmation": false,
            "deny_read_paths": ["$HOME/secret2"],
            "disabled_tools": ["tool_b"]
        }"#,
        0o644,
    );
    p.set_file(
        "/home/misa/.ai/ai.json",
        r#"{
            "model": "home-ai-model",
            "timeout_ms": 10003,
            "max_tokens": 333,
            "allowed_roots": ["$HOME/base/sub", "/etc/allowed/inner", "/outside/escape"],
            "deny_read_paths": ["$HOME/secret3"],
            "disabled_tools": ["tool_c"]
        }"#,
        0o644,
    );
    p.set_file(
        "/home/misa/.ai/policy.json",
        r#"{
            "timeout_ms": 10004,
            "model": "home-policy-model",
            "max_steps": 9,
            "temperature": 0.7,
            "require_confirmation": false,
            "deny_read_paths": ["$HOME/secret4"],
            "disabled_tools": ["tool_d"]
        }"#,
        0o644,
    );

    let cfg = Config::load(&p).unwrap();
    // Scalar priority chain verification
    assert_eq!(cfg.timeout_ms, 10004); // home policy overrides home ai(10003)/etc policy(10002)/etc ai(10001)
    assert_eq!(cfg.max_steps, 9); // home policy overrides etc policy(7) and etc ai(6)
    assert_eq!(cfg.model, "home-policy-model");
    assert_eq!(cfg.provider, "openai"); // Not overridden later; retains /etc/ai/ai.json
    assert_eq!(cfg.base_url, "https://etc-ai.example/v1");
    assert_eq!(cfg.max_tokens, 333);
    assert!((cfg.temperature - 0.7).abs() < 1e-9);

    // require_confirmation is always true
    assert!(cfg.require_confirmation);

    // deny_read_paths takes the union with $HOME expanded (also includes built-in defaults)
    for must_have in [
        "/home/misa/secret1",
        "/home/misa/secret2",
        "/home/misa/secret3",
        "/home/misa/secret4",
        "/home/misa/.ai/key",
        "/home/misa/.ai/sessions",
        "/home/misa/.ai/audit.jsonl",
    ] {
        assert!(
            cfg.deny_read_paths.iter().any(|x| x == must_have),
            "deny_read_paths is missing {}: {:?}",
            must_have,
            cfg.deny_read_paths
        );
    }
    assert!(!cfg.deny_read_paths.iter().any(|x| x.contains("$HOME")));

    // disabled_tools is a union and retains the default write_file/edit_file disabling
    for t in ["write_file", "edit_file", "tool_a", "tool_b", "tool_c", "tool_d"] {
        assert!(cfg.disabled_tools.iter().any(|x| x == t), "missing disabled tool {}", t);
    }

    // allowed_roots: the last non-empty list comes from $HOME/.ai/ai.json, filtered to the roots of /etc/ai/ai.json
    assert_eq!(
        cfg.allowed_roots,
        alloc::vec!["/home/misa/base/sub".to_string(), "/etc/allowed/inner".to_string()]
    );
    assert!(cfg.warnings.iter().any(|w| w.contains("/outside/escape")));

    // Separately verify pairwise priority along the scalar chain: when any higher layer exists, changing a lower layer does not affect the result, while changing the current highest layer takes effect immediately
    let chain: [&str; 4] = [
        "/etc/ai/ai.json",
        "/etc/ai/policy.json",
        "/home/root/.ai/ai.json",
        "/home/root/.ai/policy.json",
    ];
    let vals: [u64; 4] = [111, 222, 333, 444];
    for highest in 0..4usize {
        for low in 0..=highest {
            let mut pm = MemPlatform::new();
            for (j, pth) in chain.iter().enumerate().take(highest + 1) {
                pm.set_file(
                    pth,
                    &alloc::format!("{{\"timeout_ms\":{}}}", vals[j]),
                    0o644,
                );
            }
            assert_eq!(Config::load(&pm).unwrap().timeout_ms, vals[highest]);
            // Rewrite the lower layer (or the current highest layer) to 99999
            pm.set_file(chain[low], r#"{"timeout_ms":99999}"#, 0o644);
            let expected_after = if low < highest { vals[highest] } else { 99999 };
            assert_eq!(
                Config::load(&pm).unwrap().timeout_ms,
                expected_after,
                "result mismatch when rewriting layer {} while highest layer {} exists",
                chain[low],
                chain[highest]
            );
        }
    }

    // All out of bounds -> allowed_roots is an empty list and rejects all reads; the audit log contains config warnings
    let mut p3 = MemPlatform::new();
    p3.set_file(
        "/etc/ai/ai.json",
        r#"{"allowed_roots":["/etc"]}"#,
        0o644,
    );
    p3.set_file(
        "/home/root/.ai/ai.json",
        r#"{"allowed_roots":["/tmp","$HOME","/etc_extra"],"provider":"mock"}"#,
        0o644,
    );
    p3.set_file("/etc/keep.txt", "etc file", 0o644);
    p3.set_file("/tmp/t.txt", "tmp file", 0o644);
    let cfg3 = Config::load(&p3).unwrap();
    assert!(cfg3.allowed_roots.is_empty(), "{:?}", cfg3.allowed_roots);
    assert!(!cfg3.warnings.is_empty());

    let ctx3 = Context::with_base_bundle(cfg3, "/".to_string(), String::new());
    let policy3 = ToolPolicy::from(&ctx3.config);
    for target in ["/tmp/t.txt", "/etc/keep.txt"] {
        let args = JsonValue::object(alloc::vec![("path", target.into())]);
        let out = ctx3
            .tools
            .execute_pipeline("read_file", &args, &mut p3, &policy3);
        assert!(out.is_error, "empty allowed_roots must reject reading {}", target);
    }

    // Segment boundary: /etc_extra is not allowed by the /etc root, while /etc/sub is allowed
    assert!(!crate::pathutil::path_is_within("/etc_extra", "/etc"));
    assert!(!crate::pathutil::path_is_within("/etc_extra/x", "/etc"));
    assert!(crate::pathutil::path_is_within("/etc/sub", "/etc"));
    assert!(crate::pathutil::path_is_within("/etc/sub/x", "/etc"));
}

// ---------------- Host 9 ----------------

#[test]
fn host_9_static_source_no_forbidden_calls() {
    let needle_a = alloc::format!("{}{}", "sys", "tem(");
    let needle_b = alloc::format!("{}{}", "po", "pen(");

    let manifest = env!("CARGO_MANIFEST_DIR");
    let src_dir = std::path::Path::new(manifest).join("src");

    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(p);
            }
        }
    }

    let mut files = Vec::new();
    walk(&src_dir, &mut files);
    assert!(files.len() >= 18, "all source files should be scanned, actual {}", files.len());
    for f in &files {
        let content = std::fs::read_to_string(f).unwrap();
        assert!(
            !content.contains(&needle_a),
            "file {} contains a forbidden literal",
            f.display()
        );
        assert!(
            !content.contains(&needle_b),
            "file {} contains a forbidden literal",
            f.display()
        );
    }

    // Cargo.toml zero external dependencies check
    let cargo_toml = std::fs::read_to_string(
        std::path::Path::new(manifest).join("Cargo.toml"),
    )
    .unwrap();
    let deps_section = cargo_toml
        .split("[dependencies]")
        .nth(1)
        .unwrap_or("")
        .split('[')
        .next()
        .unwrap_or("");
    for line in deps_section.lines() {
        let t = line.trim();
        assert!(t.is_empty() || t.starts_with('#'), "external dependency exists: {}", t);
    }
}

#[test]
fn host_10_config_requires_https_and_protects_state_paths() {
    for bad in [
        "",
        "http://api.example.com/v1",
        "ftp://api.example.com/v1",
        "https://",
        "https:///v1",
        "https://api.example.com/v1 bad",
        "https://api.example.com/v1\nX-Test: 1",
    ] {
        assert!(
            crate::config::validate_base_url(bad).is_err(),
            "base_url must be rejected: {:?}",
            bad
        );
    }
    for good in [
        "https://api.deepseek.com/v1",
        "https://example.com",
        "https://example.com:8443/v1",
    ] {
        assert!(
            crate::config::validate_base_url(good).is_ok(),
            "base_url must be accepted: {:?}",
            good
        );
    }

    let mut p = MemPlatform::new();
    p.set_env("HOME", "/home/misa");
    p.set_file(
        "/etc/ai/ai.json",
        r#"{"base_url":"http://api.example.com/v1","allowed_roots":["$HOME","/tmp"],"session_dir":"/tmp/custom-sessions"}"#,
        0o644,
    );
    let err = Config::load(&p).unwrap_err();
    assert!(matches!(err, crate::types::AiError::Config(_)));

    p.set_file(
        "/etc/ai/ai.json",
        r#"{"base_url":"https://api.example.com/v1","allowed_roots":["$HOME","/tmp"],"session_dir":"/tmp/custom-sessions"}"#,
        0o644,
    );
    let cfg = Config::load(&p).unwrap();
    for must_have in [
        "/home/misa/.ai",
        "/home/misa/.ai/sessions",
        "/home/misa/.ai/key",
        "/tmp/custom-sessions",
    ] {
        assert!(
            cfg.deny_read_paths.iter().any(|x| x == must_have),
            "deny_read_paths missing {}: {:?}",
            must_have,
            cfg.deny_read_paths
        );
    }
}

#[test]
fn host_11_model_command_sets_url_model_and_api_key() {
    let mut p = MemPlatform::new();
    let mut h = MockHttp::new();

    let rc = run_cli(
        &mut p,
        &mut h,
        &[
            "/bin/ai",
            "model",
            "--url",
            "https://api.example.com/v1",
            "--model",
            "deepseek-chat",
            "--api-key",
            "sk-test-secret-123",
        ],
    );
    assert_eq!(rc, 0, "stderr={}", p.stderr_str());
    let cfg_text = p.file_str("/home/root/.ai/ai.json").expect("ai.json must be written");
    assert!(cfg_text.contains("\"base_url\":\"https://api.example.com/v1\""), "{}", cfg_text);
    assert!(cfg_text.contains("\"model\":\"deepseek-chat\""), "{}", cfg_text);
    assert_eq!(p.file_str("/home/root/.ai/key").as_deref(), Some("sk-test-secret-123"));
    assert_eq!(p.mode_of("/home/root/.ai/key"), Some(0o600));
    assert_eq!(p.mode_of("/home/root/.ai/ai.json"), Some(0o600));
    assert!(!p.stdout_str().contains("sk-test-secret-123"));
    assert!(!p.stderr_str().contains("sk-test-secret-123"));

    // show must not print the key value
    p.stdout.clear();
    p.stderr.clear();
    assert_eq!(run_cli(&mut p, &mut h, &["model"]), 0);
    let shown = p.stdout_str();
    assert!(shown.contains("https://api.example.com/v1"), "{}", shown);
    assert!(shown.contains("deepseek-chat"), "{}", shown);
    assert!(shown.contains("/home/root/.ai/key"), "{}", shown);
    assert!(!shown.contains("sk-test-secret-123"), "{}", shown);

    // preserve other fields in existing home ai.json
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"openai","temperature":0.2,"model":"old"}"#,
        0o600,
    );
    p.stdout.clear();
    p.stderr.clear();
    assert_eq!(
        run_cli(&mut p, &mut h, &["model", "set", "--model", "new-model"]),
        0
    );
    let merged = p.file_str("/home/root/.ai/ai.json").unwrap();
    assert!(merged.contains("\"provider\":\"openai\""), "{}", merged);
    assert!(merged.contains("\"temperature\":0.2"), "{}", merged);
    assert!(merged.contains("\"model\":\"new-model\""), "{}", merged);

    // invalid URL must fail with exit 2 and not overwrite config
    let before = p.file_str("/home/root/.ai/ai.json").unwrap();
    p.stdout.clear();
    p.stderr.clear();
    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &["model", "set", "--url", "http://insecure.example.com/v1"]
        ),
        2
    );
    assert_eq!(p.file_str("/home/root/.ai/ai.json").unwrap(), before);
    assert_eq!(
        run_cli(&mut p, &mut h, &["model", "set", "--api-key", "has space"]),
        2
    );

    // custom api_key_file in config is honored
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"api_key_file":"/tmp/custom/key"}"#,
        0o600,
    );
    p.stdout.clear();
    p.stderr.clear();
    assert_eq!(
        run_cli(&mut p, &mut h, &["model", "set", "--api-key", "sk-custom"]),
        0
    );
    assert_eq!(p.file_str("/tmp/custom/key").as_deref(), Some("sk-custom"));
}

#[test]
fn host_12_ai_startup_ensures_default_model_ready() {
    // Non-interactive run with no API key must fail with exit 2 and guide to `ai model set`, without reading stdin
    let mut p = MemPlatform::new();
    p.stdin_err = true;
    let mut h = MockHttp::new();
    let rc = run_cli(&mut p, &mut h, &["ask", "--provider", "deepseek", "hi"]);
    assert_eq!(rc, 2);
    assert!(p.stderr_str().contains("ai model set"), "{}", p.stderr_str());
    assert_eq!(p.stdin_reads, 0);
    assert!(h.requests.is_empty());

    // Interactive TTY triggers the setup wizard automatically and then continues the request
    let mut pi = MemPlatform::new();
    pi.stdin_tty = true;
    pi.set_stdin("https://api.example.com/v1\ndeepseek-chat\nsk-setup-key\n");
    let mut hi = MockHttp::new();
    hi.push_sse(&sse_simple_content("configured"));
    let rc = run_cli(&mut pi, &mut hi, &["ask", "--provider", "deepseek", "hi"]);
    assert_eq!(rc, 0, "stderr={}", pi.stderr_str());
    assert!(pi.stdout_str().contains("Starting interactive model configuration"), "{}", pi.stdout_str());
    assert!(!pi.stdout_str().contains("sk-setup-key"));
    assert_eq!(pi.file_str("/home/root/.ai/key").as_deref(), Some("sk-setup-key"));
    assert_eq!(pi.mode_of("/home/root/.ai/key"), Some(0o600));
    let cfg = pi.file_str("/home/root/.ai/ai.json").unwrap();
    assert!(cfg.contains("\"base_url\":\"https://api.example.com/v1\""), "{}", cfg);
    assert!(cfg.contains("\"model\":\"deepseek-chat\""), "{}", cfg);
    assert_eq!(hi.requests.len(), 1);
    assert_eq!(hi.requests[0].headers[1].1, "Bearer sk-setup-key");

    // provider=mock does not require configuration or key
    let mut pm = MemPlatform::new();
    let mut hm = MockHttp::new();
    assert_eq!(run_cli(&mut pm, &mut hm, &["ask", "--provider", "mock", "list"]), 0);
    assert!(pm.files.get("/home/root/.ai/key").is_none());
}
