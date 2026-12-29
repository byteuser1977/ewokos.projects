//! Supplementary contract tests: OpenAI SSE/protocol, key/config security, CLI ask/chat/session/config, tool and plugin details.

use crate::cli::{ai_cli_run, SHELL_CMD_MARKER};
use crate::config::Config;
use crate::context::Context;
use crate::http::{HttpClient, HttpRequest, HttpResponse};
use crate::json::{self, JsonValue};
use crate::llm::openai::OpenAiAdapter;
use crate::llm::LlmAdapter;
use crate::platform::Platform;
use crate::plugin::{base_bundle, Plugin};
use crate::session::Session;
use crate::testutil::{HttpReply, MemPlatform, MockHttp};
use crate::tools::guards::{check_shell_command, is_path_allowed_with_cwd};
use crate::tools::{Tool, ToolOutput, ToolPolicy, ToolRegistry, ToolSpec, MAX_TOOL_OUTPUT_BYTES};
use crate::types::{AgentOptions, AiError, Message};
use alloc::boxed::Box;
use alloc::collections::BTreeSet;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;

fn sargs(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn run_cli(p: &mut MemPlatform, h: &mut MockHttp, items: &[&str]) -> i32 {
    ai_cli_run(sargs(items), p, h)
}

fn sse_one_delta(delta_json: &str, finish: &str) -> String {
    let fr = if finish.is_empty() {
        "null".to_string()
    } else {
        json::quote_string(finish)
    };
    alloc::format!(
        "{{\"choices\":[{{\"delta\":{},\"finish_reason\":{}}}]}}",
        delta_json,
        fr
    )
}

fn sse_wrap(events: &[String]) -> String {
    let mut s = String::new();
    for e in events {
        s.push_str("data: ");
        s.push_str(e);
        s.push_str("\n\n");
    }
    s.push_str("data: [DONE]\n\n");
    s
}

fn sse_text(text: &str) -> String {
    let delta = alloc::format!("{{\"content\":{}}}", json::quote_string(text));
    sse_wrap(&[sse_one_delta(&delta, "stop")])
}

fn sse_tool_calls(calls: Vec<(usize, &str, &str, &str)>, finish: &str) -> String {
    // calls: (index, id, name, arguments)
    let arr: Vec<JsonValue> = calls
        .into_iter()
        .map(|(idx, id, name, args)| {
            JsonValue::object(alloc::vec![
                ("index", idx.into()),
                ("id", id.into()),
                ("type", "function".into()),
                (
                    "function",
                    JsonValue::object(alloc::vec![
                        ("name", name.into()),
                        ("arguments", args.into()),
                    ]),
                ),
            ])
        })
        .collect();
    let delta = json::to_string(&JsonValue::object(alloc::vec![(
        "tool_calls",
        JsonValue::Array(arr),
    )]));
    sse_wrap(&[sse_one_delta(&delta, finish)])
}

fn make_openai_adapter(key: &str) -> OpenAiAdapter {
    OpenAiAdapter {
        base_url: "https://api.deepseek.com/v1".to_string(),
        api_key: key.to_string(),
        model: "deepseek-chat".to_string(),
        timeout_ms: 30000,
    }
}

fn default_opts() -> AgentOptions {
    AgentOptions::default()
}

fn assert_no_key_leak(p: &MemPlatform, key: &str) {
    assert!(!p.stdout_str().contains(key), "stdout leaks the key");
    assert!(!p.stderr_str().contains(key), "stderr leaks the key");
    for (path, data) in &p.files {
        // Note: the user-provided key file legitimately contains the key; this checks that output files such as the audit log and sessions do not leak it
        if path.ends_with("audit.jsonl")
            || path.contains("/sessions/")
            || path.ends_with("/ai.json")
        {
            let text = String::from_utf8_lossy(data);
            assert!(!text.contains(key), "file {} leaks the key", path);
        }
    }
}

// ---------------- OpenAI SSE / protocol ----------------

#[test]
fn openai_sse_cross_chunk_halfline_and_utf8_every_split() {
    let d1 = sse_one_delta(r#"{"reasoning_content":"think first 🤔"}"#, "");
    let d2 = sse_one_delta(r#"{"content":"Hello, "}"#, "");
    let d3 = sse_one_delta(r#"{"content":"world 🌍!"}"#, "stop");
    let sse_lf = alloc::format!(": keep-alive\n\n{}", sse_wrap(&[d1, d2, d3]));
    let sse = sse_lf.replace('\n', "\r\n");

    // Fixed chunk-size splitting (1-byte chunks break multi-byte UTF-8 and JSON into tiny pieces)
    for step in [1usize, 2, 3, 5, 17, 64] {
        let mut h = MockHttp::new();
        h.push_sse_sizes(&sse, &[step]);
        let mut ad = make_openai_adapter("sk-k");
        let r = ad
            .complete(&mut h, &[Message::user("hi")], &[], &default_opts())
            .unwrap_or_else(|e| panic!("step {} failed: {:?}", step, e));
        assert_eq!(r.content, "Hello, world 🌍!");
        assert_eq!(r.reasoning, "think first 🤔");
        assert!(r.tool_calls.is_empty());
        assert!(!h.aborted_early, "the OpenAI adapter must not abort stream reading early after receiving the first chunk");
    }

    // Exhaustively test every 2-way split point (any position across half-lines)
    for k in 1..sse.len() {
        let mut h = MockHttp::new();
        h.push_chunks(
            200,
            0,
            alloc::vec![sse.as_bytes()[..k].to_vec(), sse.as_bytes()[k..].to_vec()],
        );
        let mut ad = make_openai_adapter("sk-k");
        let r = ad
            .complete(&mut h, &[Message::user("hi")], &[], &default_opts())
            .unwrap_or_else(|e| panic!("split at {} failed: {:?}", k, e));
        assert_eq!(r.content, "Hello, world 🌍!");
        assert_eq!(r.reasoning, "think first 🤔");
    }
}

#[test]
fn openai_sse_multiline_data_and_multitool_calls_merge() {
    // Multi-line data: event (a single SSE event split into multiple data: lines)
    let payload_json = "{\"choices\": [{\"delta\": {\"content\": \"multi-line ok\"}, \"finish_reason\": \"stop\"}]}";
    // Break into multiple data: lines between JSON tokens so the SSE parser must rejoin them with '\n'
    let multi = payload_json.replacen(", \"finish_reason\"", ",\n\"finish_reason\"", 1);
    assert!(
        multi.contains('\n'),
        "multi-line SSE test payload must actually contain multiple data lines"
    );
    let mut sse = String::new();
    for l in multi.split('\n') {
        sse.push_str("data: ");
        sse.push_str(l);
        sse.push('\n');
    }
    sse.push('\n');
    sse.push_str("data: [DONE]\n\n");

    let mut h = MockHttp::new();
    h.push_sse_sizes(&sse, &[4, 13, 2]);
    let mut ad = make_openai_adapter("sk-k");
    let r = ad
        .complete(&mut h, &[Message::user("hi")], &[], &default_opts())
        .unwrap();
    assert_eq!(r.content, "multi-line ok");

    // Multiple interleaved tool_calls, out-of-order index, incremental concatenation of name and arguments
    let sse_tools = {
        let e1 = json::parse(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_B","type":"function","function":{"name":"gr","arguments":"{\"pat"}},{"index":0,"id":"call_A","type":"function","function":{"name":"read_","arguments":"{\"pa"}}]}}]}"#,
        )
        .unwrap();
        let e2 = json::parse(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"th\":\"/tmp/a.txt\"}"}},{"index":1,"function":{"name":"ep","arguments":"tern\":\"x\"}"}}]},"finish_reason":"tool_calls"}]}"#,
        )
        .unwrap();
        sse_wrap(&[json::to_string(&e1), json::to_string(&e2)])
    };

    let mut h2 = MockHttp::new();
    h2.push_sse_sizes(&sse_tools, &[7, 3, 19]);
    let mut ad2 = make_openai_adapter("sk-k");
    let r2 = ad2
        .complete(&mut h2, &[Message::user("hi")], &[], &default_opts())
        .unwrap();
    assert_eq!(r2.tool_calls.len(), 2);
    assert_eq!(r2.tool_calls[0].id, "call_A");
    assert_eq!(r2.tool_calls[0].name, "read_file");
    assert_eq!(
        json::parse(&r2.tool_calls[0].arguments)
            .unwrap()
            .get("path")
            .unwrap()
            .as_str()
            .unwrap(),
        "/tmp/a.txt"
    );
    assert_eq!(r2.tool_calls[1].id, "call_B");
    assert_eq!(r2.tool_calls[1].name, "grep");
    assert_eq!(
        json::parse(&r2.tool_calls[1].arguments)
            .unwrap()
            .get("pattern")
            .unwrap()
            .as_str()
            .unwrap(),
        "x"
    );
}

#[test]
fn openai_reasoning_content_does_not_pollute_answer() {
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-reason");
    let mut h = MockHttp::new();
    let sse = sse_wrap(&[
        sse_one_delta(
            r#"{"reasoning_content":"internal reasoning must not appear in the final answer"}"#,
            "",
        ),
        sse_one_delta(r#"{"content":"this is the final answer"}"#, "stop"),
    ]);
    h.push_sse(&sse);
    let code = run_cli(&mut p, &mut h, &["ask", "--mode", "shell", "explain"]);
    assert_eq!(code, 0);
    assert!(p.stdout_str().contains("this is the final answer"));
    assert!(!p
        .stdout_str()
        .contains("internal reasoning must not appear in the final answer"));
}

#[test]
fn openai_nonstream_json_fallback() {
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-nonstream");
    let mut h = MockHttp::new();
    h.push_chunks(
        200,
        0,
        alloc::vec!["{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"non-streaming compatibility succeeded\"},\"finish_reason\":\"stop\"}]}".as_bytes().to_vec()],
    );
    assert_eq!(run_cli(&mut p, &mut h, &["ask", "hello"]), 0);
    assert_eq!(p.stdout_str(), "non-streaming compatibility succeeded\n");

    // Non-streaming shell tool_calls can also propose
    let mut p2 = MemPlatform::new();
    p2.set_env("EWOK_AI_API_KEY", "sk-nonstream");
    let mut h2 = MockHttp::new();
    h2.push_chunks(
        200,
        0,
        alloc::vec![b"{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"command\\\":\\\"ls -la\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}".to_vec()],
    );
    assert_eq!(
        run_cli(
            &mut p2,
            &mut h2,
            &["ask", "--mode", "shell", "list details"]
        ),
        0
    );
    assert_eq!(
        p2.stdout_str()
            .trim_end_matches('\n')
            .split('\n')
            .next_back()
            .unwrap(),
        "@@EWOK_AI_CMD@@ls -la"
    );
}

#[test]
fn openai_error_cases_exit3_and_never_leak_key() {
    let key = "sk-LIVE-SECRET-abc123XYZ";
    let cases: Vec<HttpReply> = alloc::vec![
        HttpReply::Body {
            status: 500,
            error_code: 0,
            chunks: alloc::vec![alloc::format!(
                "{{\"error\":{{\"message\":\"internal {}\"}}}}",
                key
            )
            .into_bytes()],
        },
        HttpReply::Body {
            status: 401,
            error_code: 0,
            chunks: alloc::vec![b"Unauthorized".to_vec()],
        },
        HttpReply::Body {
            status: 200,
            error_code: -42,
            chunks: alloc::vec![sse_text("should not succeed").into_bytes()],
        },
        HttpReply::Body {
            status: 200,
            error_code: 0,
            chunks: alloc::vec![alloc::format!(
                "{{\"error\":{{\"message\":\"bad key {}\"}}}}",
                key
            )
            .into_bytes()],
        },
        HttpReply::Body {
            status: 200,
            error_code: 0,
            chunks: alloc::vec![alloc::format!(
                "data: {{\"error\":{{\"message\":\"quota {}\"}}}}\n\ndata: [DONE]\n\n",
                key
            )
            .into_bytes()],
        },
        HttpReply::Fail(AiError::Http("TLS handshake timeout".to_string())),
        HttpReply::Fail(AiError::Http(alloc::format!("connect failed for {}", key))),
    ];

    for reply in cases {
        let mut p = MemPlatform::new();
        p.set_env("EWOK_AI_API_KEY", key);
        let mut h = MockHttp::new();
        match reply {
            HttpReply::Body {
                status,
                error_code,
                chunks,
            } => {
                for ch in chunks {
                    if error_code != 0 {
                        h.push_error_code(error_code, core::str::from_utf8(&ch).unwrap_or(""));
                    } else if status != 200 {
                        h.push_status(status, core::str::from_utf8(&ch).unwrap_or(""));
                    } else {
                        h.push_chunks(status, error_code, alloc::vec::Vec::from([ch]));
                    }
                }
            }
            HttpReply::Fail(e) => h.push_err(e),
        }
        let code = run_cli(
            &mut p,
            &mut h,
            &["ask", "--mode", "shell", "--session", "err", "test error"],
        );
        assert_eq!(code, 3, "all HTTP/API errors must exit 3");
        assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));
        assert_no_key_leak(&p, key);

        let audit = p.file_str("/home/root/.ai/audit.jsonl").unwrap();
        let line = audit.trim_end_matches('\n');
        let v = json::parse(line).expect("the audit line must be valid JSON");
        assert!(v.get("error").and_then(|e| e.as_str()).is_some());
        assert!(v.get("proposal").unwrap().is_null());
    }
}

#[test]
fn openai_request_shape_url_headers_timeout_body() {
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-shape-key");
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"base_url":"https://api.example.com/v1///","model":"my-model","timeout_ms":12345,"max_tokens":77,"temperature":0.25}"#,
        0o600,
    );
    let mut h = MockHttp::new();
    h.push_sse(&sse_text("ok"));
    assert_eq!(run_cli(&mut p, &mut h, &["ask", "hello world"]), 0);

    let req = &h.requests[0];
    assert_eq!(req.url, "https://api.example.com/v1/chat/completions");
    assert_eq!(req.timeout_ms, 12345);
    assert_eq!(req.headers.len(), 2);
    assert_eq!(req.headers[0].0, "Content-Type");
    assert_eq!(req.headers[0].1, "application/json");
    assert_eq!(req.headers[1].0, "Authorization");
    assert_eq!(req.headers[1].1, "Bearer sk-shape-key");

    let body = json::parse(core::str::from_utf8(&req.body).unwrap()).unwrap();
    assert_eq!(body.get("stream").unwrap().as_bool(), Some(true));
    assert_eq!(body.get("model").unwrap().as_str(), Some("my-model"));
    assert_eq!(body.get("max_tokens").unwrap().as_u64(), Some(77));
    assert!((body.get("temperature").unwrap().as_f64().unwrap() - 0.25).abs() < 1e-9);
    let msgs = body.get("messages").unwrap().as_array().unwrap();
    assert_eq!(msgs[0].get("role").unwrap().as_str(), Some("system"));
    let sys_content = msgs[0].get("content").unwrap().as_str().unwrap();
    assert!(sys_content.contains("EwokOS") && sys_content.contains(';'));
    let tools = body.get("tools").unwrap().as_array().unwrap();
    let names: BTreeSet<&str> = tools
        .iter()
        .map(|t| {
            t.get("function")
                .unwrap()
                .get("name")
                .unwrap()
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(names.len(), 4);
    assert!(
        names.contains("shell")
            && names.contains("read_file")
            && names.contains("grep")
            && names.contains("glob")
    );
}

#[test]
fn stream_callback_abort_semantics_rust_helper() {
    // Rust-side verification of callback true = continue / false = abort semantics (the Host 10 C-layer tinyhttpsc stub test is completed by R2 in M2)
    let mut h = MockHttp::new();
    h.push_chunks(
        200,
        0,
        alloc::vec![b"chunk1".to_vec(), b"chunk2".to_vec(), b"chunk3".to_vec()],
    );
    let req = HttpRequest {
        url: "https://example.test".to_string(),
        headers: Vec::new(),
        body: Vec::new(),
        timeout_ms: 1000,
    };
    let mut got: Vec<Vec<u8>> = Vec::new();
    let resp: HttpResponse = h
        .post(&req, &mut |c| {
            got.push(c.to_vec());
            got.len() < 2
        })
        .unwrap();
    assert_eq!(resp.status, 200);
    assert_eq!(got, alloc::vec![b"chunk1".to_vec(), b"chunk2".to_vec()]);
    assert!(
        h.aborted_early,
        "when aborted at chunk 2, chunk 3 must not enter the callback"
    );

    let mut h2 = MockHttp::new();
    h2.push_chunks(
        200,
        0,
        alloc::vec![b"chunk1".to_vec(), b"chunk2".to_vec(), b"chunk3".to_vec()],
    );
    let mut got2: Vec<Vec<u8>> = Vec::new();
    h2.post(&req, &mut |c| {
        got2.push(c.to_vec());
        true
    })
    .unwrap();
    assert_eq!(
        got2.len(),
        3,
        "when true is returned consistently, all three chunks must enter the callback"
    );
}

// ---------------- Agent read-only tool loop and valid history ----------------

fn assert_valid_tool_history(messages: &[JsonValue]) {
    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].get("role").unwrap().as_str().unwrap();
        if role == "assistant" {
            if let Some(tcs) = messages[i].get("tool_calls").and_then(|t| t.as_array()) {
                let expected: BTreeSet<&str> = tcs
                    .iter()
                    .map(|tc| tc.get("id").unwrap().as_str().unwrap())
                    .collect();
                let mut seen = BTreeSet::new();
                for j in 0..tcs.len() {
                    let tool_msg = messages.get(i + 1 + j).unwrap_or_else(|| {
                        panic!("missing tool message after assistant tool_calls")
                    });
                    assert_eq!(tool_msg.get("role").unwrap().as_str(), Some("tool"));
                    seen.insert(tool_msg.get("tool_call_id").unwrap().as_str().unwrap());
                }
                assert_eq!(expected, seen, "tool_call_id must correspond one-to-one");
                i += 1 + tcs.len();
                continue;
            }
        }
        i += 1;
    }
}

#[test]
fn agent_readonly_tools_loop_then_final_answer_and_history_valid() {
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-agent");
    p.set_file(
        "/tmp/docs/note.txt",
        "alpha beta gamma\nsecond line\n",
        0o600,
    );

    let mut h = MockHttp::new();
    h.push_sse(&sse_tool_calls(
        alloc::vec![(0, "t1", "read_file", "{\"path\":\"/tmp/docs/note.txt\"}")],
        "tool_calls",
    ));
    h.push_sse(&sse_tool_calls(
        alloc::vec![(
            0,
            "t2",
            "grep",
            "{\"pattern\":\"gamma\",\"path\":\"/tmp/docs\"}"
        )],
        "tool_calls",
    ));
    h.push_sse(&sse_text("found gamma on line 1 of note.txt"));

    let code = run_cli(
        &mut p,
        &mut h,
        &[
            "ask",
            "--provider",
            "deepseek",
            "--session",
            "ag1",
            "look up gamma",
        ],
    );
    assert_eq!(code, 0, "stderr={}", p.stderr_str());
    assert_eq!(
        h.requests.len(),
        3,
        "after two read-only tools, the third request gives the final answer"
    );
    assert!(p.stdout_str().contains("found gamma"));
    assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));

    // The 3rd request must include the preceding assistant tool_calls and corresponding tool results
    let body3 = json::parse(core::str::from_utf8(&h.requests[2].body).unwrap()).unwrap();
    let msgs = body3.get("messages").unwrap().as_array().unwrap();
    assert_valid_tool_history(msgs);
    let all_text = json::to_string(&body3);
    assert!(all_text.contains("alpha beta gamma"));
    assert!(all_text.contains("note.txt"));

    // Reopening the session yields an identical derive_messages projection
    let s = Session::open(&mut p, "/home/root/.ai/sessions", "ag1").unwrap();
    assert_eq!(
        s.events.len(),
        6,
        "user(1) + (assistant+tool)*2(4) + assistant(1) = 6 events"
    );
    let reopened = Session::open(&mut p, "/home/root/.ai/sessions", "ag1").unwrap();
    assert_eq!(s.derive_messages(), reopened.derive_messages());

    // After feeding back the shell tool result, history is equally valid (subsequent rounds in the same session)
    let mut h2 = MockHttp::new();
    h2.push_sse(&sse_tool_calls(
        alloc::vec![(0, "sh1", "shell", "{\"command\":\"ls\"}")],
        "tool_calls",
    ));
    assert_eq!(
        run_cli(
            &mut p,
            &mut h2,
            &["ask", "--session", "ag1", "--mode", "shell", "List files"]
        ),
        0
    );
    assert_eq!(p.stdout_str().lines().last().unwrap(), "@@EWOK_AI_CMD@@ls");
    let mut h3 = MockHttp::new();
    h3.push_sse(&sse_text("follow-up answer"));
    assert_eq!(
        run_cli(&mut p, &mut h3, &["ask", "--session", "ag1", "continue"]),
        0
    );
    let body_next = json::parse(core::str::from_utf8(&h3.requests[0].body).unwrap()).unwrap();
    assert_valid_tool_history(body_next.get("messages").unwrap().as_array().unwrap());
}

// ---------------- key / ai config security ----------------

#[test]
fn key_env_priority_and_mock_never_reads_key() {
    // 1) The environment variable takes priority over the file; even if the file has 0644 permissions, the file is not read
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-env-wins-123");
    p.set_file("/home/root/.ai/key", "sk-file-loses-456", 0o644);
    let mut h = MockHttp::new();
    h.push_sse(&sse_text("env ok"));
    assert_eq!(
        run_cli(&mut p, &mut h, &["ask", "--provider", "deepseek", "hi"]),
        0
    );
    assert_eq!(h.requests[0].headers[1].1, "Bearer sk-env-wins-123");
    assert!(!p
        .read_paths
        .borrow()
        .contains(&"/home/root/.ai/key".to_string()));
    assert_no_key_leak(&p, "sk-file-loses-456");
    assert_no_key_leak(&p, "sk-env-wins-123");

    // 2) When the environment variable is an empty string, fall back to the file
    let mut p2 = MemPlatform::new();
    p2.set_env("EWOK_AI_API_KEY", "   ");
    p2.set_file("/home/root/.ai/key", "sk-file-fallback", 0o400);
    let mut h2 = MockHttp::new();
    h2.push_sse(&sse_text("file ok"));
    assert_eq!(run_cli(&mut p2, &mut h2, &["ask", "hi"]), 0);
    assert_eq!(h2.requests[0].headers[1].1, "Bearer sk-file-fallback");

    // 3) The mock provider never reads the key file and never calls HttpClient (even if a 0644 key file is configured)
    let mut p3 = MemPlatform::new();
    p3.set_file("/home/root/.ai/key", "sk-file-should-not-touch", 0o666);
    p3.set_env("EWOK_AI_API_KEY", "sk-env-should-not-touch");
    let mut h3 = MockHttp::new();
    assert_eq!(
        run_cli(&mut p3, &mut h3, &["ask", "--provider", "mock", "Hello"]),
        0
    );
    assert!(h3.requests.is_empty());
    assert!(
        p3.read_paths.borrow().is_empty(),
        "mock must not read any file (except config file existence checks)"
    );
    assert!(p3.files.contains_key("/home/root/.ai/key"));
}

#[test]
fn ai_config_outputs_json_and_never_leaks_secret() {
    let secret = "sk-ENV-SUPER-SECRET-99887766";
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", secret);
    p.set_file("/home/root/.ai/ai.json", r#"{"timeout_ms":4567}"#, 0o600);
    let mut h = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h, &["config"]), 0);
    let out = p.stdout_str();
    assert!(
        !out.contains(secret),
        "ai config stdout must not leak the env secret"
    );
    assert!(h.requests.is_empty());

    let v = json::parse(&out).expect("ai config output must be valid JSON");
    assert_eq!(v.get("provider").unwrap().as_str(), Some("deepseek"));
    assert_eq!(
        v.get("base_url").unwrap().as_str(),
        Some("https://api.deepseek.com/v1")
    );
    assert_eq!(v.get("model").unwrap().as_str(), Some("deepseek-chat"));
    assert_eq!(v.get("timeout_ms").unwrap().as_u64(), Some(4567));
    assert_eq!(v.get("max_tokens").unwrap().as_u64(), Some(512));
    assert!(v.get("temperature").unwrap().as_f64().is_some());
    assert!(v.get("allowed_roots").unwrap().as_array().is_some());
    assert!(v.get("deny_read_paths").unwrap().as_array().is_some());
    assert!(v.get("disabled_tools").unwrap().as_array().is_some());
    assert_eq!(v.get("require_confirmation").unwrap().as_bool(), Some(true));
    assert_eq!(
        v.get("api_key_source").unwrap().as_str(),
        Some("env:EWOK_AI_API_KEY")
    );

    // Compatible with passing argv[0] form (e.g. "/bin/ai") or the program name as the first argument
    let mut p_argv = MemPlatform::new();
    let mut h_argv = MockHttp::new();
    assert_eq!(
        ai_cli_run(
            sargs(&["/bin/ai", "ask", "--provider", "mock", "hi"]),
            &mut p_argv,
            &mut h_argv
        ),
        0
    );
    assert!(p_argv.stdout_str().contains("MOCK_OK"));

    // Bare argv[0] invocation (`ai` with no arguments) must show usage rather
    // than reporting the executable path itself as an unknown subcommand.
    let mut p_bare = MemPlatform::new();
    let mut h_bare = MockHttp::new();
    assert_eq!(ai_cli_run(sargs(&["/bin/ai"]), &mut p_bare, &mut h_bare), 2);
    assert!(p_bare.stderr_str().contains("Usage:"));
    assert!(!p_bare.stderr_str().contains("unknown subcommand"));
}

#[test]
fn ai_config_sources_variants() {
    let file_secret = "sk-FILE-SECRET-556677";
    let mut p = MemPlatform::new();
    p.set_file("/home/root/.ai/key", file_secret, 0o644);
    let mut h = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h, &["config"]), 0);
    let out = p.stdout_str();
    assert!(!out.contains(file_secret));
    let v = json::parse(&out).unwrap();
    assert_eq!(
        v.get("api_key_source").unwrap().as_str(),
        Some("file:/home/root/.ai/key")
    );

    // mock source
    let mut p2 = MemPlatform::new();
    p2.set_file("/home/root/.ai/ai.json", r#"{"provider":"mock"}"#, 0o600);
    let mut h2 = MockHttp::new();
    assert_eq!(run_cli(&mut p2, &mut h2, &["config"]), 0);
    let v2 = json::parse(&p2.stdout_str()).unwrap();
    assert_eq!(v2.get("api_key_source").unwrap().as_str(), Some("mock"));

    // none source (api_key_file empty and no env)
    let mut p3 = MemPlatform::new();
    p3.set_file("/home/root/.ai/ai.json", r#"{"api_key_file":""}"#, 0o600);
    let mut h3 = MockHttp::new();
    assert_eq!(run_cli(&mut p3, &mut h3, &["config"]), 0);
    let v3 = json::parse(&p3.stdout_str()).unwrap();
    assert_eq!(v3.get("api_key_source").unwrap().as_str(), Some("none"));
}

// ---------------- ask stdin / argument validation ----------------

#[test]
fn ask_stdin_eof_and_prompt_no_stdin() {
    // No prompt given: read from stdin to EOF (simulating chunked reads returning only 2 bytes each); a trailing \n is still treated as single-line input
    let mut p = MemPlatform::new();
    p.set_stdin("List the current directory\n");
    p.stdin_chunk_limit = Some(2);
    let mut h = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &["ask", "--provider", "mock", "--mode", "shell"]
        ),
        0
    );
    assert!(p.stdin_reads > 2);
    assert_eq!(
        p.stdout_str()
            .trim_end_matches('\n')
            .lines()
            .last()
            .unwrap(),
        "@@EWOK_AI_CMD@@ls"
    );

    // [prompt] given: never read stdin (even if reading stdin would error)
    let mut p2 = MemPlatform::new();
    p2.stdin_err = true;
    let mut h2 = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p2,
            &mut h2,
            &["ask", "--provider", "mock", "--mode", "shell", "List files"],
        ),
        0
    );
    assert_eq!(
        p2.stdin_reads, 0,
        "stdin must not be read when a prompt is provided"
    );

    // When multi-line user input (with internal newlines) produces a valid proposal, the last line still outputs @@EWOK_AI_CMD@@<cmd> (P1-3)
    let mut p3 = MemPlatform::new();
    p3.set_env("EWOK_AI_API_KEY", "sk-ml");
    p3.set_stdin("first line request\nsecond line request\n");
    let mut h3 = MockHttp::new();
    h3.push_sse(&sse_tool_calls(
        alloc::vec![(0, "c1", "shell", "{\"command\":\"ls\"}")],
        "tool_calls",
    ));
    assert_eq!(run_cli(&mut p3, &mut h3, &["ask", "--mode", "shell"]), 0);
    assert_eq!(
        p3.stdout_str()
            .trim_end_matches('\n')
            .lines()
            .last()
            .unwrap(),
        "@@EWOK_AI_CMD@@ls"
    );

    // stdin exceeds 1 MiB -> controlled exit 2
    let mut p4 = MemPlatform::new();
    p4.stdin_data = alloc::vec![b'a'; 1024 * 1024 + 16];
    p4.stdin_chunk_limit = Some(65536);
    let mut h4 = MockHttp::new();
    assert_eq!(run_cli(&mut p4, &mut h4, &["ask", "--provider", "mock"]), 2);
    assert!(h4.requests.is_empty());
}

#[test]
fn cli_session_id_and_arg_validation() {
    let long65 = "a".repeat(65);
    let bad_ids = [
        "",
        "a/b",
        "../evil",
        "..",
        ".hidden",
        "a b",
        "a.b",
        "a:b",
        "a;b",
        "nonascii-é",
        long65.as_str(),
    ];
    for id in bad_ids {
        // ask (no prompt; verify arguments are validated before reading stdin)
        let mut p = MemPlatform::new();
        p.stdin_err = true;
        let mut h = MockHttp::new();
        assert_eq!(
            run_cli(
                &mut p,
                &mut h,
                &["ask", "--provider", "mock", "--session", id]
            ),
            2,
            "ask should reject session ID {:?}",
            id
        );
        assert_eq!(p.stdin_reads, 0);

        // chat
        let mut pc = MemPlatform::new();
        let mut hc = MockHttp::new();
        assert_eq!(
            run_cli(
                &mut pc,
                &mut hc,
                &["chat", "--provider", "mock", "--session", id]
            ),
            2
        );

        // session show
        let mut ps = MemPlatform::new();
        let mut hs = MockHttp::new();
        assert_eq!(run_cli(&mut ps, &mut hs, &["session", "show", id]), 2);
    }

    // Valid boundary IDs
    let id64 = "A".repeat(64);
    for ok_id in ["a", "A_b-1", id64.as_str()] {
        let mut p = MemPlatform::new();
        let mut h = MockHttp::new();
        assert_eq!(
            run_cli(
                &mut p,
                &mut h,
                &["ask", "--provider", "mock", "--session", ok_id, "hi"],
            ),
            0,
            "valid ID {:?} must not be rejected",
            ok_id
        );
    }

    // Other argument errors -> exit 2 and no stdin read
    let bad_argvs: Vec<Vec<&str>> = alloc::vec![
        alloc::vec![],
        alloc::vec!["unknown-cmd"],
        alloc::vec!["ask", "--provider", "claude", "hi"],
        alloc::vec!["ask", "--mode", "bash", "hi"],
        alloc::vec!["ask", "--mode"],
        alloc::vec!["ask", "--session"],
        alloc::vec!["ask", "--unknown-flag", "hi"],
        alloc::vec!["ask", "prompt1", "prompt2"],
        alloc::vec!["ask", "--prompt", "hi"],
        alloc::vec!["chat", "--mode", "shell"],
        alloc::vec!["chat", "extra"],
        alloc::vec!["chat", "--provider", "bad"],
        alloc::vec!["session"],
        alloc::vec!["session", "delete", "x"],
        alloc::vec!["session", "list", "extra"],
        alloc::vec!["session", "show"],
        alloc::vec!["config", "extra"],
    ];
    for argv in bad_argvs {
        let mut p = MemPlatform::new();
        p.stdin_err = true;
        let mut h = MockHttp::new();
        let code = ai_cli_run(sargs(&argv), &mut p, &mut h);
        assert_eq!(
            code, 2,
            "arguments {:?} should exit 2, actual {}",
            argv, code
        );
        assert_eq!(
            p.stdin_reads, 0,
            "invalid arguments must not block reading stdin: {:?}",
            argv
        );
        assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));
    }

    // Corrupted config JSON -> config error exit 2
    let mut pc = MemPlatform::new();
    pc.set_file("/home/root/.ai/ai.json", "{broken", 0o600);
    let mut hc = MockHttp::new();
    assert_eq!(
        run_cli(&mut pc, &mut hc, &["ask", "--provider", "mock", "hi"]),
        2
    );
    assert_eq!(run_cli(&mut pc, &mut hc, &["config"]), 2);
}

// ---------------- chat multi-turn / EOF / proposal ----------------

#[test]
fn chat_exit_quit_eof_and_partial_reads() {
    for input in [
        "exit\n",
        "quit\n",
        "exit",
        "quit",
        "",
        "\n\n  \nexit\n",
        "exit\r\nquit\r\n",
        "  exit  \n",
        "exit\nhello\n",
    ] {
        let mut p = MemPlatform::new();
        p.set_stdin(input);
        p.stdin_chunk_limit = Some(1);
        let mut h = MockHttp::new();
        assert_eq!(
            run_cli(&mut p, &mut h, &["chat", "--provider", "mock"]),
            0,
            "chat input {:?} should exit 0 normally",
            input
        );
        assert!(h.requests.is_empty());
        assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));
    }

    // Multi-turn chat (1-byte chunked reads + CRLF + an EOF remainder line without a trailing newline)
    let mut p = MemPlatform::new();
    p.set_stdin("Hello\r\nList files\r\nhello no trailing newline");
    p.stdin_chunk_limit = Some(3);
    let mut h = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &["chat", "--provider", "mock", "--session", "chat1"]
        ),
        0
    );
    let out = p.stdout_str();
    assert_eq!(
        out.matches("MOCK_OK").count(),
        2,
        "should process two rounds of non-list input: {}",
        out
    );
    assert!(out.contains("proposed command: ls"));
    assert!(
        !out.contains(SHELL_CMD_MARKER),
        "chat mode must not output the shell bridge marker"
    );

    let s = Session::open(&mut p, "/home/root/.ai/sessions", "chat1").unwrap();
    // Plain-text rounds have 2 events each (user+assistant); the shell proposal round has 3 events (user+assistant+tool_result): 2+3+2=7
    assert_eq!(s.events.len(), 7);
    let s2 = Session::open(&mut p, "/home/root/.ai/sessions", "chat1").unwrap();
    assert_eq!(s.derive_messages(), s2.derive_messages());

    // chat carries history across rounds (derive_messages projected from session JSONL)
    let mut p2 = MemPlatform::new();
    p2.set_env("EWOK_AI_API_KEY", "sk-chat-hist");
    p2.set_stdin("My name is Alice\nWhat is my name\nexit\n");
    let mut h2 = MockHttp::new();
    h2.push_sse(&sse_text("Your name is Alice"));
    h2.push_sse(&sse_text("Your name is Alice"));
    assert_eq!(run_cli(&mut p2, &mut h2, &["chat", "--session", "mem"]), 0);
    assert_eq!(h2.requests.len(), 2);
    let body2 = json::parse(core::str::from_utf8(&h2.requests[1].body).unwrap()).unwrap();
    let msgs = body2.get("messages").unwrap().as_array().unwrap();
    // system + user1 + assistant1 + user2 = 4 messages
    assert_eq!(
        msgs.len(),
        4,
        "second-round messages should include the first-round Q&A history: {}",
        json::to_string(&body2)
    );
    assert!(json::to_string(&body2).contains("My name is Alice"));

    // Single-round API error -> exit 3
    let mut p3 = MemPlatform::new();
    p3.set_env("EWOK_AI_API_KEY", "sk-chat-err");
    p3.set_stdin("Hello\nexit\n");
    let mut h3 = MockHttp::new();
    h3.push_status(500, "boom");
    assert_eq!(
        run_cli(&mut p3, &mut h3, &["chat", "--provider", "openai"]),
        3
    );
    assert_no_key_leak(&p3, "sk-chat-err");
}

// ---------------- session list / show, permissions, and audit ----------------

#[test]
fn session_list_show_contract() {
    // Directory missing -> list exits 0 without error
    let mut p = MemPlatform::new();
    let mut h = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h, &["session", "list"]), 0);
    assert!(p.stdout_str().is_empty());

    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &[
                "ask",
                "--provider",
                "mock",
                "--session",
                "alpha",
                "Hello world"
            ]
        ),
        0
    );
    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &[
                "ask",
                "--provider",
                "mock",
                "--session",
                "beta",
                "List files"
            ]
        ),
        0
    );

    let mut h2 = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h2, &["session", "list"]), 0);
    let list_out = p.stdout_str();
    assert!(list_out.contains("alpha") && list_out.contains("beta"));
    assert!(list_out.contains("events=2"));
    assert!(list_out.contains("Hello world"));

    // Clear stdout then test show
    p.stdout.clear();
    assert_eq!(run_cli(&mut p, &mut h2, &["session", "show", "alpha"]), 0);
    let show_out = p.stdout_str();
    assert!(show_out.contains("Hello world") && show_out.contains("MOCK_OK"));

    let mut p3 = MemPlatform::new();
    let mut h3 = MockHttp::new();
    assert_eq!(
        run_cli(&mut p3, &mut h3, &["session", "show", "nonexistent"]),
        2
    );
}

#[test]
fn session_and_audit_permissions_and_fallback_home() {
    let mut p = MemPlatform::new();
    let mut h = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p,
            &mut h,
            &[
                "ask",
                "--provider",
                "mock",
                "--session",
                "perm1",
                "List files"
            ]
        ),
        0
    );
    assert_eq!(p.mode_of("/home/root/.ai").map(|m| m & 0o777), Some(0o700));
    assert_eq!(
        p.mode_of("/home/root/.ai/sessions").map(|m| m & 0o777),
        Some(0o700)
    );
    assert_eq!(
        p.mode_of("/home/root/.ai/sessions/perm1.jsonl")
            .map(|m| m & 0o777),
        Some(0o600)
    );
    assert_eq!(
        p.mode_of("/home/root/.ai/audit.jsonl").map(|m| m & 0o777),
        Some(0o600)
    );
    // Triggering trailing-line repair calls write_file_0600 (unique .tmp.<seq> then rename over the target)
    p.set_file(
        "/home/root/.ai/sessions/perm1.jsonl",
        &alloc::format!(
            "{}{{\"incomplete\":",
            p.file_str("/home/root/.ai/sessions/perm1.jsonl").unwrap()
        ),
        0o600,
    );
    let repaired = Session::open(&mut p, "/home/root/.ai/sessions", "perm1").unwrap();
    assert!(repaired.repaired_on_open);
    assert!(p
        .renames
        .iter()
        .any(|(from, to)| from.contains(".jsonl.tmp.") && to.ends_with("perm1.jsonl")));

    let audit = p.file_str("/home/root/.ai/audit.jsonl").unwrap();
    assert!(!audit.is_empty());
    for line in audit.lines() {
        let v = json::parse(line).expect("each audit record must be valid JSON");
        for key in [
            "ts",
            "session",
            "provider",
            "model",
            "prompt_summary",
            "proposal",
            "error",
        ] {
            assert!(
                v.get(key).is_some(),
                "audit record is missing field {}: {}",
                key,
                line
            );
        }
        assert_eq!(v.get("session").unwrap().as_str(), Some("perm1"));
        assert_eq!(v.get("provider").unwrap().as_str(), Some("mock"));
        assert_eq!(v.get("proposal").unwrap().as_str(), Some("ls"));
        assert!(v.get("error").unwrap().is_null());
    }

    // HOME unset falls back to /home/root (setting cwd elsewhere proves it does not depend on cwd)
    let mut p2 = MemPlatform::new();
    p2.unset_env("HOME");
    p2.cwd = "/tmp".to_string();
    let mut h2 = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut p2,
            &mut h2,
            &["ask", "--provider", "mock", "List files"]
        ),
        0
    );
    assert!(p2.file_str("/home/root/.ai/audit.jsonl").is_some());
    assert!(p2
        .file_str("/home/root/.ai/sessions/default.jsonl")
        .is_some());

    // Audit write failure does not block the main flow (exit 0; stderr only warns)
    let mut p3 = MemPlatform::new();
    p3.fail_append_paths
        .push("/home/root/.ai/audit.jsonl".to_string());
    let mut h3 = MockHttp::new();
    assert_eq!(
        run_cli(&mut p3, &mut h3, &["ask", "--provider", "mock", "Hello"]),
        0
    );
    assert!(p3.stdout_str().contains("MOCK_OK"));
    assert!(p3.stderr_str().contains("warning"));
}

// ---------------- mock_script and Q7 guardrail end-to-end ----------------

#[test]
fn mock_script_cyclic_and_q7_rejection() {
    let mut p = MemPlatform::new();
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["cd /tmp", {"command":"pwd"}]}"#,
        0o600,
    );
    let mut h = MockHttp::new();

    // ask across processes in the same session: consume cyclically in session request order
    for (i, expect_cmd) in ["cd /tmp", "pwd", "cd /tmp", "pwd"].iter().enumerate() {
        assert_eq!(
            run_cli(
                &mut p,
                &mut h,
                &["ask", "--mode", "shell", "--session", "cyc", "execute"]
            ),
            0,
            "attempt {} failed",
            i
        );
        assert_eq!(
            p.stdout_str()
                .trim_end_matches('\n')
                .lines()
                .last()
                .unwrap(),
            alloc::format!("@@EWOK_AI_CMD@@{}", expect_cmd)
        );
        p.stdout.clear();
    }

    // In-process multi-turn chat cyclic consumption
    let mut pc = MemPlatform::new();
    pc.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["ls", "pwd"]}"#,
        0o600,
    );
    pc.set_stdin("one\ntwo\nthree\nexit\n");
    let mut hc = MockHttp::new();
    assert_eq!(run_cli(&mut pc, &mut hc, &["chat"]), 0);
    let cout = pc.stdout_str();
    assert_eq!(cout.matches("proposed command: ls").count(), 2);
    assert_eq!(cout.matches("proposed command: pwd").count(), 1);

    // Q7: a dangerous command is rejected by the guardrail and suggests using ; instead; it is not executed, no marker line is output, and exit 0 allows exit
    let mut pq = MemPlatform::new();
    pq.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["cd /tmp && ls"]}"#,
        0o600,
    );
    let mut hq = MockHttp::new();
    assert_eq!(
        run_cli(
            &mut pq,
            &mut hq,
            &["ask", "--mode", "shell", "enter tmp and list directory"]
        ),
        0
    );
    let qout = pq.stdout_str();
    assert!(
        !qout.contains(SHELL_CMD_MARKER),
        "a dangerous command must never output the marker: {}",
        qout
    );
    assert!(!qout.contains("@@EWOK_AI_CMD@@cd /tmp && ls"));
    assert!(
        qout.contains(';'),
        "the rejection explanation must suggest using ; to separate commands: {}",
        qout
    );
    assert!(qout.contains("rejected") || qout.contains("guardrail"));

    // Q7: a valid cd proposal can produce a proposal through the shell tool
    pq.stdout.clear();
    pq.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["cd /tmp"]}"#,
        0o600,
    );
    assert_eq!(
        run_cli(&mut pq, &mut hq, &["ask", "--mode", "shell", "enter tmp"]),
        0
    );
    assert_eq!(
        pq.stdout_str()
            .trim_end_matches('\n')
            .lines()
            .last()
            .unwrap(),
        "@@EWOK_AI_CMD@@cd /tmp"
    );

    // §8.2: configuring only mock_script (without provider) also uses the mock provider
    let mut pm = MemPlatform::new();
    pm.set_file(
        "/home/root/.ai/ai.json",
        r#"{"mock_script":["echo hi"]}"#,
        0o600,
    );
    let mut hm = MockHttp::new();
    assert_eq!(
        run_cli(&mut pm, &mut hm, &["ask", "--mode", "shell", "test"]),
        0
    );
    assert_eq!(
        pm.stdout_str()
            .trim_end_matches('\n')
            .lines()
            .last()
            .unwrap(),
        "@@EWOK_AI_CMD@@echo hi"
    );

    // A mock_script proposal of deny_commands (reboot) is rejected
    let mut pr = MemPlatform::new();
    pr.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["/sbin/reboot"]}"#,
        0o600,
    );
    let mut hr = MockHttp::new();
    assert_eq!(
        run_cli(&mut pr, &mut hr, &["ask", "--mode", "shell", "reboot"]),
        0
    );
    assert!(!pr.stdout_str().contains(SHELL_CMD_MARKER));
    assert!(pr.stdout_str().contains("deny_commands"));
}

// ---------------- Additional tool / guardrail / pipeline unit tests ----------------

#[test]
fn guards_disabled_tools_and_custom_deny() {
    let mut p = MemPlatform::new();
    p.set_file("/tmp/ok.txt", "data", 0o600);
    let mut cfg = Config {
        allowed_roots: alloc::vec!["/tmp".to_string()],
        ..Default::default()
    };
    cfg.disabled_tools.push("shell".to_string());
    let ctx = Context::with_base_bundle(cfg, "/tmp".to_string(), String::new());
    let policy = ToolPolicy::from(&ctx.config);

    let sh_args = JsonValue::object(alloc::vec![("command", "ls".into())]);
    let out = ctx
        .tools
        .execute_pipeline("shell", &sh_args, &mut p, &policy);
    assert!(out.is_error && out.proposal.is_none());
    assert!(check_shell_command("ls", &policy.deny_commands, &policy.disabled_tools).is_err());

    // Disabling a read-only tool takes effect too
    let mut policy2 = policy.clone();
    policy2.disabled_tools.push("read_file".to_string());
    let rf_args = JsonValue::object(alloc::vec![("path", "/tmp/ok.txt".into())]);
    assert!(
        ctx.tools
            .execute_pipeline("read_file", &rf_args, &mut p, &policy2)
            .is_error
    );

    // Default-disabled write tools cannot be executed even if unregistered
    let w_args = JsonValue::object(alloc::vec![("path", "/tmp/x".into())]);
    assert!(
        ctx.tools
            .execute_pipeline("write_file", &w_args, &mut p, &policy)
            .is_error
    );
    assert!(!p.files.contains_key("/tmp/x"));

    // Custom deny_commands additions take effect
    let mut policy3 = policy.clone();
    policy3.deny_commands.push("cat".to_string());
    assert!(check_shell_command(
        "cat /etc/hostname",
        &policy3.deny_commands,
        &policy3.disabled_tools
    )
    .is_err());
}

#[test]
fn tools_read_file_64kib_limit_both_platform_modes() {
    let exact = alloc::vec![b'x'; 64 * 1024];
    let over = alloc::vec![b'x'; 64 * 1024 + 1];
    for truncating in [false, true] {
        let mut p = MemPlatform::new();
        p.truncate_read_at_max = truncating;
        p.set_bytes("/tmp/exact.bin", &exact, 0o644);
        p.set_bytes("/tmp/over.bin", &over, 0o644);
        let cfg = Config {
            allowed_roots: alloc::vec!["/tmp".to_string()],
            ..Default::default()
        };
        let ctx = Context::with_base_bundle(cfg, "/tmp".to_string(), String::new());
        let policy = ToolPolicy::from(&ctx.config);

        let ok_out = ctx.tools.execute_pipeline(
            "read_file",
            &JsonValue::object(alloc::vec![("path", "/tmp/exact.bin".into())]),
            &mut p,
            &policy,
        );
        assert!(!ok_out.is_error && ok_out.content.len() == 64 * 1024);

        let over_out = ctx.tools.execute_pipeline(
            "read_file",
            &JsonValue::object(alloc::vec![("path", "/tmp/over.bin".into())]),
            &mut p,
            &policy,
        );
        assert!(
            over_out.is_error,
            "oversized files should be rejected in both truncating={} modes",
            truncating
        );
        assert!(over_out.content.contains("64 KiB"));
    }
}

#[test]
fn tools_grep_glob_limits_and_traversal_guards() {
    let mut p = MemPlatform::new();
    p.set_file("/tmp/tree/top.rs", "fn main() { need() }", 0o644);
    p.set_file("/tmp/tree/a.txt", "alpha\nneedle here\n", 0o644);
    p.set_file("/tmp/tree/ab.txt", "needle2", 0o644);
    p.set_file("/tmp/tree/sub/b.rs", "pub fn need() {}", 0o644);
    p.set_file("/tmp/tree/sub/c.txt", "nothing", 0o644);
    // A protected key file contains a marker string; it lies within allowed_roots but within deny_read_paths
    p.set_file("/home/root/.ai/key", "NEEDLE_SECRET_IN_KEY", 0o600);

    let cfg = Config {
        allowed_roots: alloc::vec!["/tmp".to_string(), "/home/root".to_string()],
        ..Default::default()
    };
    let ctx = Context::with_base_bundle(cfg, "/tmp/tree".to_string(), String::new());
    let policy = ToolPolicy::from(&ctx.config);

    // grep single file and directory recursion
    let g_file = ctx.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "needle".into()),
            ("path", "/tmp/tree/a.txt".into()),
        ]),
        &mut p,
        &policy,
    );
    assert!(!g_file.is_error && g_file.content.contains("2: needle here"));

    let g_dir = ctx.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "need".into()),
            ("path", "/tmp/tree".into())
        ]),
        &mut p,
        &policy,
    );
    assert!(g_dir.content.contains("top.rs") && g_dir.content.contains("b.rs"));

    // grep traversal must not read deny_read_paths (even if the path is in allowed_roots and the target is outside its subdirectories)
    let mut policy_root = policy.clone();
    policy_root.allowed_roots = alloc::vec!["/".to_string()];
    p.read_paths.borrow_mut().clear();
    let g_secret = ctx.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "NEEDLE_SECRET_IN_KEY".into()),
            ("path", "/home".into())
        ]),
        &mut p,
        &policy_root,
    );
    assert!(!g_secret.content.contains("NEEDLE_SECRET_IN_KEY"));
    assert!(
        !p.read_paths
            .borrow()
            .contains(&"/home/root/.ai/key".to_string()),
        "grep must not open the key file"
    );

    // glob basic patterns
    let glob_args = |pat: &str| {
        JsonValue::object(alloc::vec![
            ("pattern", pat.into()),
            ("path", "/tmp/tree".into()),
        ])
    };
    let g1 = ctx
        .tools
        .execute_pipeline("glob", &glob_args("*.txt"), &mut p, &policy);
    assert!(g1.content.contains("a.txt") && g1.content.contains("ab.txt"));
    assert!(
        !g1.content.contains("c.txt"),
        "*.txt must not match files in subdirectories: {}",
        g1.content
    );

    let g2 = ctx
        .tools
        .execute_pipeline("glob", &glob_args("?.txt"), &mut p, &policy);
    assert!(g2.content.contains("/a.txt") && !g2.content.contains("ab.txt"));

    let g3 = ctx
        .tools
        .execute_pipeline("glob", &glob_args("**/*.rs"), &mut p, &policy);
    assert!(
        g3.content.contains("top.rs") && g3.content.contains("sub/b.rs"),
        "**/*.rs should match both zero-level and multi-level directories: {}",
        g3.content
    );

    // glob also respects deny_read_paths
    let g4 = ctx.tools.execute_pipeline(
        "glob",
        &JsonValue::object(alloc::vec![
            ("pattern", "**/*key*".into()),
            ("path", "/home".into())
        ]),
        &mut {
            let mut pm = MemPlatform::new();
            pm.set_file("/home/root/.ai/key", "s", 0o600);
            pm
        },
        &policy_root,
    );
    assert!(
        !g4.content.contains(".ai/key"),
        "glob must not list the denied key path: {}",
        g4.content
    );

    // Depth limit: files within d1..d8 are found; files within d9 are not found
    let mut pd = MemPlatform::new();
    let mut p8 = String::from("/tmp/deep");
    for i in 1..=8 {
        p8.push_str(&alloc::format!("/d{}", i));
    }
    pd.set_file(&alloc::format!("{}/hit8.txt", p8), "TARGET_LINE", 0o644);
    let p9 = alloc::format!("{}/d9", p8);
    pd.set_file(&alloc::format!("{}/hit9.txt", p9), "TARGET_LINE", 0o644);
    let cfgd = Config {
        allowed_roots: alloc::vec!["/tmp".to_string()],
        ..Default::default()
    };
    let ctxd = Context::with_base_bundle(cfgd, "/tmp".to_string(), String::new());
    let policyd = ToolPolicy::from(&ctxd.config);
    let gd = ctxd.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "TARGET_LINE".into()),
            ("path", "/tmp/deep".into())
        ]),
        &mut pd,
        &policyd,
    );
    assert!(
        gd.content.contains("hit8.txt"),
        "should be found within depth 8: {}",
        gd.content
    );
    assert!(
        !gd.content.contains("hit9.txt"),
        "must not be found at depth >8: {}",
        gd.content
    );

    // File count limit <=500
    let mut pm = MemPlatform::new();
    for i in 0..600 {
        pm.set_file(&alloc::format!("/tmp/many/f{}.txt", i), "hit", 0o644);
    }
    let cfgm = Config {
        allowed_roots: alloc::vec!["/tmp".to_string()],
        ..Default::default()
    };
    let ctxm = Context::with_base_bundle(cfgm, "/tmp".to_string(), String::new());
    let policym = ToolPolicy::from(&ctxm.config);
    let gm = ctxm.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "hit".into()),
            ("path", "/tmp/many".into())
        ]),
        &mut pm,
        &policym,
    );
    let match_lines = gm.content.lines().filter(|l| l.contains(":1: hit")).count();
    assert!(
        match_lines <= 500 && match_lines > 0,
        "file count limit should be <=500, actual {}",
        match_lines
    );

    // Output byte limit <=256 KiB
    let mut pb = MemPlatform::new();
    let mut big = String::new();
    for _ in 0..500 {
        big.push_str(&"z".repeat(1000));
        big.push_str(" MATCH\n");
    }
    pb.set_file("/tmp/big.txt", &big, 0o644);
    let cfgb = Config {
        allowed_roots: alloc::vec!["/tmp".to_string()],
        ..Default::default()
    };
    let ctxb = Context::with_base_bundle(cfgb, "/tmp".to_string(), String::new());
    let policyb = ToolPolicy::from(&ctxb.config);
    let gb = ctxb.tools.execute_pipeline(
        "grep",
        &JsonValue::object(alloc::vec![
            ("pattern", "MATCH".into()),
            ("path", "/tmp/big.txt".into())
        ]),
        &mut pb,
        &policyb,
    );
    assert!(
        gb.content.len() <= 256 * 1024 + 256,
        "total output bytes exceed the limit: {}",
        gb.content.len()
    );
}

struct OrderTool {
    log: Rc<RefCell<Vec<&'static str>>>,
    reject: bool,
}

impl Tool for OrderTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "order_test".to_string(),
            description: "test".to_string(),
            parameters: JsonValue::object(alloc::vec![("type", "object".into())]),
            is_read_only: true,
        }
    }

    fn guard(
        &self,
        _args: &JsonValue,
        _p: &dyn Platform,
        _policy: &ToolPolicy,
    ) -> Result<(), AiError> {
        self.log.borrow_mut().push("guards");
        if self.reject {
            Err(AiError::Guard("test guard reject".to_string()))
        } else {
            Ok(())
        }
    }

    fn execute(
        &self,
        _args: &JsonValue,
        _p: &mut dyn Platform,
        _policy: &ToolPolicy,
    ) -> Result<ToolOutput, AiError> {
        self.log.borrow_mut().push("execute");
        Ok(ToolOutput::ok("z".repeat(MAX_TOOL_OUTPUT_BYTES + 5000)))
    }
}

#[test]
fn tools_pipeline_order_and_post_execute_cap() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut reg = ToolRegistry::new();
    reg.register(Box::new(OrderTool {
        log: log.clone(),
        reject: false,
    }));
    let mut p = MemPlatform::new();
    let policy = ToolPolicy::from(&Config::default());
    let out = reg.execute_pipeline(
        "order_test",
        &JsonValue::Object(alloc::collections::BTreeMap::new()),
        &mut p,
        &policy,
    );
    assert_eq!(&*log.borrow(), &alloc::vec!["guards", "execute"]);
    assert!(
        out.content.len() <= MAX_TOOL_OUTPUT_BYTES,
        "post_execute must cap output within 256 KiB including truncation notice"
    );
    assert!(out
        .content
        .ends_with("(tool output truncated at the 256 KiB limit)"));

    log.borrow_mut().clear();
    let mut reg2 = ToolRegistry::new();
    reg2.register(Box::new(OrderTool {
        log: log.clone(),
        reject: true,
    }));
    let out2 = reg2.execute_pipeline(
        "order_test",
        &JsonValue::Object(alloc::collections::BTreeMap::new()),
        &mut p,
        &policy,
    );
    assert_eq!(
        &*log.borrow(),
        &alloc::vec!["guards"],
        "execute must not be entered after guard rejects"
    );
    assert!(out2.is_error);
}

// ---------------- Context / Plugin / path helpers ----------------

struct ExtraPlugin;

impl Plugin for ExtraPlugin {
    fn name(&self) -> &'static str {
        "extra"
    }

    fn inject(&self) -> &'static [&'static str] {
        &["custom-service"]
    }

    fn provide(&self, ctx: &mut Context) {
        ctx.system_prompt
            .add_section("Extra Rules", "Extra plugin injected".to_string());
        ctx.tools.register(Box::new(OrderTool {
            log: Rc::new(RefCell::new(Vec::new())),
            reject: false,
        }));
    }
}

#[test]
fn context_plugin_base_bundle_and_inject_deps() {
    let cfg = Config::default();
    let ctx = Context::with_base_bundle(cfg, "/tmp/work".to_string(), "/bin".to_string());
    assert_eq!(ctx.tools.len(), 4);
    for t in ["shell", "read_file", "grep", "glob"] {
        assert!(ctx.tools.contains(t));
    }
    assert!(!ctx.tools.contains("write_file") && !ctx.tools.contains("edit_file"));
    assert_eq!(ctx.plugins.len(), base_bundle().len());
    let prompt_text = ctx.system_prompt_text();
    assert!(prompt_text.contains("Role") && prompt_text.contains("Environment"));
    assert!(
        prompt_text.contains("/tmp/work")
            && prompt_text.contains(';')
            && prompt_text.contains("&&")
    );

    let mut ctx2 = Context::new(Config::default(), "/".to_string(), String::new());
    assert!(
        ctx2.register_plugin(&ExtraPlugin).is_err(),
        "registration should be rejected when an injected dependency service is missing"
    );
    ctx2.provide_service("custom-service");
    assert!(ctx2.register_plugin(&ExtraPlugin).is_ok());
    assert!(ctx2.system_prompt_text().contains("Extra plugin injected"));
    assert!(ctx2.tools.contains("order_test"));
}

#[test]
fn path_and_session_id_helpers_and_default_stderr() {
    use crate::pathutil::{is_valid_session_id, normalize_path, path_is_within};
    assert_eq!(normalize_path("a/./b/../c", "/x/y"), "/x/y/a/c");
    assert_eq!(normalize_path("../../z", "/a"), "/z");
    assert!(path_is_within("/tmp/a/b", "/tmp"));
    assert!(!path_is_within("/tmpfoo", "/tmp"));
    assert!(path_is_within("/anything", "/"));
    assert!(!is_path_allowed_with_cwd(
        "/tmpfoo/x",
        "/",
        &["/tmp".into()],
        &[],
        false
    ));

    assert!(is_valid_session_id("a"));
    assert!(is_valid_session_id(&"x".repeat(64)));
    assert!(!is_valid_session_id(""));
    assert!(!is_valid_session_id(&"x".repeat(65)));
    assert!(!is_valid_session_id("a/b"));

    // When write_stderr is not overridden, it forwards to write_stdout by default
    struct DefaultStderrP {
        buf: Vec<u8>,
    }
    impl Platform for DefaultStderrP {
        fn read_file(&self, _: &str, _: usize) -> Result<Vec<u8>, AiError> {
            Err(AiError::Io("nf".into()))
        }
        fn write_file_0600(&mut self, _: &str, _: &[u8]) -> Result<(), AiError> {
            Ok(())
        }
        fn append_file_0600(&mut self, _: &str, _: &[u8]) -> Result<(), AiError> {
            Ok(())
        }
        fn mkdirs_0700(&mut self, _: &str) -> Result<(), AiError> {
            Ok(())
        }
        fn rename(&mut self, _: &str, _: &str) -> Result<(), AiError> {
            Ok(())
        }
        fn list_dir(&self, _: &str) -> Result<Vec<String>, AiError> {
            Ok(Vec::new())
        }
        fn file_mode(&self, _: &str) -> Result<u32, AiError> {
            Err(AiError::Io("nf".into()))
        }
        fn getcwd(&self) -> Result<String, AiError> {
            Ok("/".to_string())
        }
        fn getenv(&self, _: &str) -> Option<String> {
            None
        }
        fn time_ms(&self) -> u64 {
            0
        }
        fn sleep_ms(&mut self, _: u64) -> Result<(), AiError> {
            Ok(())
        }
        fn entropy(&mut self, _: &mut [u8]) -> Result<(), AiError> {
            Ok(())
        }
        fn read_stdin(&mut self, _: &mut [u8]) -> Result<usize, AiError> {
            Ok(0)
        }
        fn write_stdout(&mut self, data: &[u8]) -> Result<(), AiError> {
            self.buf.extend_from_slice(data);
            Ok(())
        }
    }
    let mut dp = DefaultStderrP { buf: Vec::new() };
    dp.write_stderr(b"fallback").unwrap();
    assert_eq!(dp.buf, b"fallback");
}

#[test]
fn config_max_steps_and_custom_key_file_protection() {
    // Configure custom max_steps=2: the CLI AgentLoop stops at step 2
    let mut p = MemPlatform::new();
    p.set_env("EWOK_AI_API_KEY", "sk-ms2");
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"max_steps":2,"api_key_file":"/tmp/custom.key"}"#,
        0o600,
    );
    p.set_file("/tmp/custom.key", "secret-custom-key", 0o600);
    p.set_file("/tmp/normal.txt", "hello", 0o600);
    let mut h = MockHttp::new();
    for _ in 0..5 {
        h.push_sse(&sse_tool_calls(
            alloc::vec![(0, "t1", "read_file", "{\"path\":\"/tmp/normal.txt\"}")],
            "tool_calls",
        ));
    }
    assert_eq!(run_cli(&mut p, &mut h, &["ask", "loop"]), 0);
    assert_eq!(
        h.requests.len(),
        2,
        "config max_steps=2 should call the LLM exactly 2 times"
    );

    // Custom api_key_file is also protected by the path guardrail
    let cfg = Config::load(&p).unwrap();
    let policy = ToolPolicy::from(&cfg);
    let ctx = Context::with_base_bundle(cfg, "/tmp".to_string(), String::new());
    let out = ctx.tools.execute_pipeline(
        "read_file",
        &JsonValue::object(alloc::vec![("path", "/tmp/custom.key".into())]),
        &mut p,
        &policy,
    );
    assert!(out.is_error && !out.content.contains("secret-custom-key"));
}

#[test]
fn session_list_ignores_non_jsonl_files() {
    let mut p = MemPlatform::new();
    p.set_file("/home/root/.ai/sessions/not-a-session.txt", "ignore", 0o600);
    p.set_file("/home/root/.ai/sessions/bad$id.jsonl", "{}", 0o600);
    let mut h = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h, &["session", "list"]), 0);
    assert!(!p.stdout_str().contains("not-a-session"));
    assert!(!p.stdout_str().contains("bad$id"));
}

// ---------------- R4 M1 review issue closure tests (P1-1 ~ P1-4 / P2) ----------------

fn assert_no_orphan_tool_messages(messages: &[Message]) {
    use crate::types::{ContentBlock, Role};
    let mut seen_call_ids = alloc::collections::BTreeSet::new();
    for m in messages {
        // First check tool results in this message: their tool_call_id must have appeared in tool_calls of an earlier Assistant message
        for b in &m.content {
            if let ContentBlock::ToolResult { tool_call_id, .. } = b {
                assert_eq!(m.role, Role::Tool);
                assert!(
                    seen_call_ids.contains(tool_call_id),
                    "found orphan tool message tool_call_id={} with no preceding matching tool_calls",
                    tool_call_id
                );
            }
        }
        // Then register the tool_calls initiated by this Assistant message for use by later ToolResults
        if m.role == Role::Assistant {
            for b in &m.content {
                if let ContentBlock::ToolCall(tc) = b {
                    seen_call_ids.insert(tc.id.clone());
                }
            }
        }
    }
}

#[test]
fn fix_p1_1_trim_never_leaves_orphan_tool_messages() {
    use crate::types::ToolCall;

    // Different paddings place the discard cursor at User, Assistant, the 1st ToolResult, and the 2nd ToolResult respectively
    for pad in [700usize, 1100, 1550, 2100, 2600] {
        let mut p = MemPlatform::new();
        let dir = "/home/root/.ai/sessions";
        let mut raw = String::new();
        for g in 0..500u32 {
            if raw.len() > 320 * 1024 {
                break;
            }
            let a_id = alloc::format!("call_{}_a", g);
            let b_id = alloc::format!("call_{}_b", g);
            let user_text = alloc::format!("user-{}-{}", g, "u".repeat(pad));
            let events = alloc::vec![
                crate::session::SessionEvent::User {
                    ts: (g * 10) as u64,
                    text: user_text,
                },
                crate::session::SessionEvent::Assistant {
                    ts: (g * 10 + 1) as u64,
                    content: String::new(),
                    reasoning: String::new(),
                    tool_calls: alloc::vec![
                        ToolCall {
                            id: a_id.clone(),
                            name: "read_file".to_string(),
                            arguments: "{\"path\":\"/tmp/a\"}".to_string(),
                        },
                        ToolCall {
                            id: b_id.clone(),
                            name: "grep".to_string(),
                            arguments: "{\"pattern\":\"x\"}".to_string(),
                        },
                    ],
                },
                crate::session::SessionEvent::ToolResult {
                    ts: (g * 10 + 2) as u64,
                    tool_call_id: a_id,
                    name: "read_file".to_string(),
                    content: "r".repeat(pad),
                    is_error: false,
                },
                crate::session::SessionEvent::ToolResult {
                    ts: (g * 10 + 3) as u64,
                    tool_call_id: b_id,
                    name: "grep".to_string(),
                    content: "s".repeat(pad),
                    is_error: false,
                },
            ];
            for ev in &events {
                raw.push_str(&ev.to_jsonl_line());
            }
        }
        p.set_file(&alloc::format!("{}/trim.jsonl", dir), &raw, 0o600);
        let mut s = Session::open(&mut p, dir, "trim").unwrap();
        assert!(s.trimmed_on_open && !s.events.is_empty());
        assert!(s.events[0].ts() > 0, "after open trimming, the earliest event group should have been dropped; actual first ts={}", s.events[0].ts());
        assert!(
            p.files.get(&s.path).unwrap().len() <= crate::session::SESSION_TRIM_TARGET_BYTES,
            "file size after open trimming must be <=192 KiB"
        );
        assert_no_orphan_tool_messages(&s.derive_messages());

        // Then trigger trimming on the append path to verify the on-disk byte count exactly matches the in-memory kept bytes and there are no orphan tools
        for i in 0..60u32 {
            s.append(
                &mut p,
                crate::session::SessionEvent::User {
                    ts: 10_000 + i as u64,
                    text: alloc::format!("append-{}-{}", i, "z".repeat(pad)),
                },
            )
            .unwrap();
            let on_disk = p.files.get(&s.path).unwrap();
            assert!(on_disk.len() <= crate::session::SESSION_MAX_BYTES);
            // Whenever an append triggers trimming, the result must be <=192 KiB (unless the only remaining single event is itself >192 KiB; events in this test are far smaller than 192 KiB and do not hit that boundary)
            if on_disk.len() < 190 * 1024 {
                assert_no_orphan_tool_messages(&s.derive_messages());
            }
            assert_no_orphan_tool_messages(&s.derive_messages());
            assert_eq!(
                on_disk.len(),
                s.events.iter().map(|ev| ev.to_jsonl_line().len()).sum::<usize>(),
                "after trimming, the in-memory event sequence and on-disk bytes must match (accurate byte subtraction)"
            );
        }
        // Verify the newest event is retained (the end is exactly append-59 from the last append)
        match s.events.last().unwrap() {
            crate::session::SessionEvent::User { text, .. } => {
                assert!(
                    text.starts_with("append-59-"),
                    "the newest event should be retained: {}",
                    text
                );
            }
            other => panic!(
                "the last event should be the User event of the latest append, actual {:?}",
                other
            ),
        }
        // On-disk content must exactly match the line-by-line serialization of the in-memory event sequence (no leftover orphan lines, accurate byte recomputation)
        let expected_disk: String = s.events.iter().map(|ev| ev.to_jsonl_line()).collect();
        assert_eq!(
            p.files.get(&s.path).unwrap(),
            expected_disk.as_bytes(),
            "on-disk content must exactly match the trimmed in-memory event sequence"
        );

        // Reopening yields an identical projection with no orphans
        let reopened = Session::open(&mut p, dir, "trim").unwrap();
        assert_eq!(s.derive_messages(), reopened.derive_messages());
        assert_no_orphan_tool_messages(&reopened.derive_messages());
    }
}

#[test]
fn fix_p1_1_explicit_first_toolresult_orphan_cleanup() {
    use crate::types::ToolCall;
    let mut p = MemPlatform::new();
    // Directly construct an in-memory Session event sequence: a single oversized User event makes the next retained position land exactly on a ToolResult
    let dir = "/home/root/.ai/sessions";
    p.set_file(&alloc::format!("{}/direct.jsonl", dir), "", 0o600);
    let mut s = Session::open(&mut p, dir, "direct").unwrap();
    let big = "x".repeat(130 * 1024);
    for i in 0..3u32 {
        s.append(
            &mut p,
            crate::session::SessionEvent::Assistant {
                ts: i as u64,
                content: big.clone(),
                reasoning: String::new(),
                tool_calls: alloc::vec![ToolCall {
                    id: alloc::format!("c{}", i),
                    name: "read_file".to_string(),
                    arguments: "{}".to_string(),
                }],
            },
        )
        .unwrap();
        s.append(
            &mut p,
            crate::session::SessionEvent::ToolResult {
                ts: i as u64,
                tool_call_id: alloc::format!("c{}", i),
                name: "read_file".to_string(),
                content: "ok".to_string(),
                is_error: false,
            },
        )
        .unwrap();
    }
    assert_no_orphan_tool_messages(&s.derive_messages());
}

#[test]
fn fix_p1_2_long_non_ascii_json_parse_and_invalid_utf8() {
    // 2/3/4-byte UTF-8 mixed long string (é 2B, € 3B, 😀 4B), 50k groups totaling 200k code points
    let unit = "é€😀";
    let content = unit.repeat(50_000);
    let quoted = json::quote_string(&content);
    let parsed = json::parse(&quoted).expect("a long multi-byte string must parse successfully");
    assert_eq!(parsed.as_str().unwrap(), content);
    assert_eq!(json::to_string(&parsed), quoted);

    // Combination of adjacent escape characters, newline escapes, and leading/trailing multi-byte characters
    let tricky = "😀start\"quote\"\\backslash\nnewline\ttab€";
    let parsed_t = json::parse(&json::quote_string(tricky)).unwrap();
    assert_eq!(parsed_t.as_str().unwrap(), tricky);

    // Invalid UTF-8 byte sequences (via parse_bytes) all return Err without panicking
    for bad_bytes in [
        alloc::vec![b'"', 0xFF, b'"'],
        alloc::vec![b'"', 0xC0, 0x80, b'"'],       // overlong
        alloc::vec![b'"', 0xE2, 0x82], // truncated 3-byte sequence with no closing quote
        alloc::vec![b'"', 0xED, 0xA0, 0x80, b'"'], // UTF-8-encoded surrogate
        alloc::vec![b'"', 0xF4, 0x90, 0x80, 0x80, b'"'], // > U+10FFFF
    ] {
        assert!(
            json::parse_bytes(&bad_bytes).is_err(),
            "invalid UTF-8 must be rejected: {:?}",
            bad_bytes
        );
    }
}

#[test]
fn fix_p1_3_shell_mode_multiline_prompt_emits_marker_last_line() {
    // stdin multi-line prompt + mock_script command -> last line @@EWOK_AI_CMD@@<cmd>
    let mut p = MemPlatform::new();
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["cd /tmp"]}"#,
        0o600,
    );
    p.set_stdin("first line: please change directory\nsecond line: enter /tmp\n");
    let mut h = MockHttp::new();
    assert_eq!(run_cli(&mut p, &mut h, &["ask", "--mode", "shell"]), 0);
    let out = p.stdout_str();
    let last = out
        .trim_end_matches('\n')
        .lines()
        .last()
        .unwrap()
        .to_string();
    assert_eq!(last, "@@EWOK_AI_CMD@@cd /tmp", "full stdout: {:?}", out);

    // Positional argument containing a newline prompt + OpenAI proposals of ls -> the last line is still the marker line
    let mut p2 = MemPlatform::new();
    p2.set_env("EWOK_AI_API_KEY", "sk-ml2");
    let mut h2 = MockHttp::new();
    h2.push_sse(&sse_tool_calls(
        alloc::vec![(0, "c1", "shell", "{\"command\":\"ls -la\"}")],
        "tool_calls",
    ));
    assert_eq!(
        run_cli(
            &mut p2,
            &mut h2,
            &["ask", "--mode", "shell", "please list\ncurrent directory"]
        ),
        0
    );
    assert_eq!(
        p2.stdout_str()
            .trim_end_matches('\n')
            .lines()
            .last()
            .unwrap(),
        "@@EWOK_AI_CMD@@ls -la"
    );
}

#[test]
fn fix_p1_4_mock_script_text_and_mixed_cycle() {
    use crate::config::MockStep;

    // 1) Plain text {"text":"plain answer"} -> plain-text output, no marker line, exit 0, bypasses HttpClient
    let mut p = MemPlatform::new();
    p.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":[{"text":"plain answer"}]}"#,
        0o600,
    );
    let mut h = MockHttp::new();
    assert_eq!(
        run_cli(&mut p, &mut h, &["ask", "--mode", "shell", "List files"]),
        0
    );
    assert_eq!(p.stdout_str(), "plain answer\n");
    assert!(!p.stdout_str().contains(SHELL_CMD_MARKER));
    assert!(h.requests.is_empty());

    // 2) Mixed command/text script cyclic ask across processes: cmd1 -> text -> cmd2 -> cmd1 ...
    let mut pm = MemPlatform::new();
    pm.set_file(
        "/home/root/.ai/ai.json",
        r#"{"provider":"mock","mock_script":["cd /tmp", {"text":"plain-text answer"}, {"command":"pwd"}]}"#,
        0o600,
    );
    let mut hm = MockHttp::new();
    for round in 0..2 {
        // Step 1: command proposal cd /tmp
        assert_eq!(
            run_cli(
                &mut pm,
                &mut hm,
                &["ask", "--mode", "shell", "--session", "mix", "go"]
            ),
            0
        );
        assert_eq!(
            pm.stdout_str()
                .trim_end_matches('\n')
                .lines()
                .last()
                .unwrap(),
            "@@EWOK_AI_CMD@@cd /tmp",
            "round {}",
            round
        );
        pm.stdout.clear();

        // Step 2: plain-text answer, no marker, the turn ends naturally with exit 0
        assert_eq!(
            run_cli(
                &mut pm,
                &mut hm,
                &["ask", "--mode", "shell", "--session", "mix", "hi"]
            ),
            0
        );
        assert_eq!(pm.stdout_str(), "plain-text answer\n");
        assert!(!pm.stdout_str().contains(SHELL_CMD_MARKER));
        pm.stdout.clear();

        // Step 3: command proposal pwd
        assert_eq!(
            run_cli(
                &mut pm,
                &mut hm,
                &["ask", "--mode", "shell", "--session", "mix", "go"]
            ),
            0
        );
        assert_eq!(
            pm.stdout_str()
                .trim_end_matches('\n')
                .lines()
                .last()
                .unwrap(),
            "@@EWOK_AI_CMD@@pwd"
        );
        pm.stdout.clear();
    }
    assert!(hm.requests.is_empty());

    // 3) Compile-compatibility verification for externally constructing Config directly with Vec<MockStep>
    let direct_cfg = Config {
        provider: "mock".to_string(),
        mock_script: alloc::vec![
            MockStep::Command("ls".to_string()),
            MockStep::Text("direct construction".to_string()),
        ],
        ..Config::default()
    };
    assert_eq!(direct_cfg.mock_script.len(), 2);

    // 4) Unrecognized script elements / non-string fields -> Config error exit 2; never silently fall back to the default ls
    for bad_json in [
        r#"{"provider":"mock","mock_script":[{"foo":"bar"}]}"#,
        r#"{"provider":"mock","mock_script":[{}]}"#,
        r#"{"provider":"mock","mock_script":[{"command":123}]}"#,
        r#"{"provider":"mock","mock_script":[{"text":null}]}"#,
        r#"{"provider":"mock","mock_script":[42]}"#,
        r#"{"provider":"mock","mock_script":"ls"}"#,
    ] {
        let mut pb = MemPlatform::new();
        pb.set_file("/home/root/.ai/ai.json", bad_json, 0o600);
        let mut hb = MockHttp::new();
        assert_eq!(
            run_cli(&mut pb, &mut hb, &["ask", "--mode", "shell", "List files"]),
            2,
            "invalid mock_script must exit 2 (Config error): {}",
            bad_json
        );
        assert!(!pb.stdout_str().contains(SHELL_CMD_MARKER));
        assert!(!pb.stdout_str().contains("ls"));
    }
}

#[test]
fn fix_p2_shell_execute_self_check_and_allowed_roots_empty_base() {
    use crate::tools::builtin::ShellTool;
    // 1) Directly calling ShellTool.execute (bypassing the registry guards stage) is also rejected by the internal self-check
    let tool = ShellTool;
    let mut p = MemPlatform::new();
    let policy = ToolPolicy::from(&Config::default());
    for bad_cmd in [
        "reboot",
        "cd /tmp && ls",
        "ls\npwd",
        "/sbin/shutdown -h now",
    ] {
        let args = JsonValue::object(alloc::vec![("command", bad_cmd.into())]);
        let res = tool.execute(&args, &mut p, &policy);
        assert!(
            matches!(res, Err(AiError::Guard(_))),
            "ShellTool::execute self-check must reject {:?}",
            bad_cmd
        );
    }
    let ok_args = JsonValue::object(alloc::vec![("command", "ls".into())]);
    let ok_res = tool.execute(&ok_args, &mut p, &policy).unwrap();
    assert_eq!(ok_res.proposal.as_deref(), Some("ls"));

    // 2) When /etc/ai/ai.json explicitly configures allowed_roots: [] (empty array), the bound is empty -> the filter result is empty
    let mut pe = MemPlatform::new();
    pe.set_file("/etc/ai/ai.json", r#"{"allowed_roots":[]}"#, 0o644);
    pe.set_file(
        "/home/root/.ai/ai.json",
        r#"{"allowed_roots":["/tmp"]}"#,
        0o600,
    );
    pe.set_file("/tmp/exists.txt", "real content", 0o644);
    let cfg_e = Config::load(&pe).unwrap();
    assert!(
        cfg_e.allowed_roots.is_empty(),
        "an explicit empty bound array should yield an empty filter result, actual {:?}",
        cfg_e.allowed_roots
    );
    let ctx_e = Context::with_base_bundle(cfg_e.clone(), "/tmp".to_string(), String::new());
    let pol_e = ToolPolicy::from(&cfg_e);
    let rf = ctx_e.tools.execute_pipeline(
        "read_file",
        &JsonValue::object(alloc::vec![("path", "/tmp/exists.txt".into())]),
        &mut pe,
        &pol_e,
    );
    assert!(
        rf.is_error && rf.content.contains("guardrail"),
        "rejection with empty allowed_roots must come from the guardrail: {}",
        rf.content
    );

    // Control: when /etc/ai/ai.json is missing the key ({}) or the file does not exist, fall back to the built-in default bound, retaining /tmp
    let mut pm1 = MemPlatform::new();
    pm1.set_file("/etc/ai/ai.json", r#"{}"#, 0o644);
    assert_eq!(
        Config::load(&pm1).unwrap().allowed_roots,
        alloc::vec!["/home/root".to_string(), "/tmp".to_string()]
    );
    let pm2 = MemPlatform::new();
    assert_eq!(
        Config::load(&pm2).unwrap().allowed_roots,
        alloc::vec!["/home/root".to_string(), "/tmp".to_string()]
    );
}

// ---------------- TTY thinking chain and progress UI ----------------

use crate::agent::{AgentEvent, AgentObserver};
use crate::llm::LlmEvent;
use crate::progress::{ThinkingMode, TuiProgress};

#[test]
fn tui_live_sse_emits_reasoning_before_http_post_returns() {
    let first_event = sse_one_delta(r#"{"reasoning_content":"first fragment"}"#, "");
    let second_event = sse_one_delta(r#"{"reasoning_content":" and second"}"#, "");
    let sse = alloc::format!(
        "data: {}\r\n\r\ndata: {}\r\n\r\ndata: [DONE]\r\n\r\n",
        first_event,
        second_event
    );
    let bytes = sse.as_bytes();
    let split = sse.find("and second").unwrap() + 3;
    let chunks = alloc::vec![bytes[..split].to_vec(), bytes[split..].to_vec()];

    struct MidStreamCheckHttp {
        chunks: Vec<Vec<u8>>,
        collected: Rc<RefCell<String>>,
        first_visible_before_chunk_two: bool,
    }
    impl HttpClient for MidStreamCheckHttp {
        fn post(
            &mut self,
            _req: &HttpRequest,
            on_chunk: &mut dyn FnMut(&[u8]) -> bool,
        ) -> Result<HttpResponse, AiError> {
            for (idx, chunk) in self.chunks.iter().enumerate() {
                if idx == 1 {
                    self.first_visible_before_chunk_two =
                        self.collected.borrow().contains("first fragment");
                }
                if !on_chunk(chunk) {
                    break;
                }
            }
            Ok(HttpResponse {
                status: 200,
                error_code: 0,
            })
        }
    }

    let collected = Rc::new(RefCell::new(String::new()));
    let mut http = MidStreamCheckHttp {
        chunks,
        collected: Rc::clone(&collected),
        first_visible_before_chunk_two: false,
    };
    let mut ad = make_openai_adapter("sk-live");
    let mut cb = |ev: LlmEvent| match ev {
        LlmEvent::ReasoningDelta(text) => collected.borrow_mut().push_str(&text),
    };
    let response = ad
        .complete_with_events(
            &mut http,
            &[Message::user("hi")],
            &[],
            &default_opts(),
            &mut cb,
        )
        .unwrap();
    assert!(
        http.first_visible_before_chunk_two,
        "SSE reasoning from an earlier event must be emitted before the next HTTP body chunk arrives"
    );
    assert_eq!(collected.borrow().as_str(), "first fragment and second");
    assert_eq!(response.reasoning, "first fragment and second");
}

#[test]
fn tui_live_sse_every_split_matches_canonical_response() {
    let e1 =
        json::parse(r#"{"choices":[{"delta":{"reasoning_content":"line one \u5148"}}]}"#).unwrap();
    let e2 = json::parse(r#"{"choices":[{"delta":{"reasoning_content":" + emoji 🤔 and 2"}}]}"#)
        .unwrap();
    let e3 = json::parse(r#"{"choices":[{"delta":{"content":"final answer"}}]}"#).unwrap();
    // Multi-line data payload tests pending-data joining with embedded newlines during live tracking.
    let e1_multi = json::to_string(&e1).replace(",\"delta\"", ",\n\"delta\"");
    let mut sse = String::from("\u{FEFF}");
    for line in e1_multi.split('\n') {
        sse.push_str("data: ");
        sse.push_str(line);
        sse.push_str("\r\n");
    }
    sse.push_str("\r\n: keep-alive\r\n");
    sse.push_str(&alloc::format!("data: {}\r\n\r\n", json::to_string(&e2)));
    sse.push_str(&alloc::format!("data: {}\r\n\r\n", json::to_string(&e3)));
    sse.push_str("data: [DONE]\r\n\r\n");

    for k in 1..sse.len() {
        let mut h = MockHttp::new();
        h.push_chunks(
            200,
            0,
            alloc::vec![sse.as_bytes()[..k].to_vec(), sse.as_bytes()[k..].to_vec()],
        );
        let mut ad = make_openai_adapter("sk-split");
        let mut streamed_reasoning = String::new();
        let mut cb = |ev: LlmEvent| match ev {
            LlmEvent::ReasoningDelta(text) => streamed_reasoning.push_str(&text),
        };
        let r = ad
            .complete_with_events(
                &mut h,
                &[Message::user("hi")],
                &[],
                &default_opts(),
                &mut cb,
            )
            .unwrap_or_else(|err| panic!("live split at {} failed: {:?}", k, err));
        assert_eq!(r.content, "final answer");
        assert_eq!(
            streamed_reasoning, r.reasoning,
            "concatenated live deltas must equal canonical reasoning at split {}",
            k
        );
        assert_eq!(r.reasoning, "line one \u{5148} + emoji 🤔 and 2");
    }
}

#[test]
fn ask_tty_thinking_progress_redacts_secrets_and_preserves_stdout() {
    let key = "sk-tui-reasoning-secret";
    let mut p = MemPlatform::new();
    p.stderr_tty = true;
    p.set_env("EWOK_AI_API_KEY", key);
    let reasoning = alloc::format!(
        "plan with key {} and escape \u{001b}[31mred\u{001b}[0m\n{}",
        key,
        "detail ".repeat(1500)
    );
    // Prepend a read-only tool round first so tool progress and a later shell proposal are both exercised.
    let mut h2 = MockHttp::new();
    p.set_file("/tmp/ok.txt", "hello", 0o600);
    h2.push_sse(&sse_tool_calls(
        alloc::vec![(0, "call_r", "read_file", r#"{"path":"/tmp/ok.txt"}"#)],
        "tool_calls",
    ));
    let final_shell = alloc::format!(
        "{}{}",
        sse_wrap(&[
            sse_one_delta(
                &alloc::format!("{{\"reasoning_content\":{}}}", json::quote_string(&reasoning)),
                ""
            ),
            sse_one_delta(
                "{\"tool_calls\":[{\"index\":0,\"id\":\"call_s\",\"function\":{\"name\":\"shell\",\"arguments\":\"{\\\"command\\\":\\\"ls\\\"}\"}}]}",
                "tool_calls",
            ),
        ]),
        ""
    );
    h2.push_sse(&final_shell);

    let code = run_cli(&mut p, &mut h2, &["ask", "--mode", "shell", "list files"]);
    assert_eq!(code, 0, "stderr={}", p.stderr_str());
    assert_no_key_leak(&p, key);
    let stdout = p.stdout_str();
    assert_eq!(
        stdout.trim_end_matches('\n').lines().last().unwrap(),
        &alloc::format!("{}ls", SHELL_CMD_MARKER)
    );
    assert!(
        !stdout.contains("plan with key"),
        "reasoning must stay off stdout"
    );
    assert!(
        !stdout.contains("[thinking]"),
        "TUI headings must stay off stdout"
    );
    assert!(
        !stdout.contains("[answer]"),
        "answer section label must stay off stdout"
    );

    let stderr = p.stderr_str();
    assert!(
        !stderr.contains('\u{001b}'),
        "model ESC bytes must be stripped from TTY stderr"
    );
    assert!(
        stderr.contains("[thinking]"),
        "stderr should contain thinking header"
    );
    assert!(
        stderr.contains("***"),
        "model reasoning key must be redacted"
    );
    assert!(
        stderr.contains("(preview)"),
        "long reasoning should use preview mode"
    );
    assert!(
        stderr.contains("[tool] read_file | ok"),
        "read-only tool completion must be shown"
    );
    assert!(
        stderr.contains("[tool] shell | propose command: ls"),
        "shell tool must be labeled as a proposal"
    );
    assert!(
        stderr.contains("[answer]"),
        "answer section divider should be shown on TTY stderr"
    );
}

#[test]
fn ask_thinking_switches_and_truncated_stream_error_behavior() {
    // Auto mode on non-TTY stderr emits no progress and keeps exact legacy stdout.
    let mut p_auto = MemPlatform::new();
    p_auto.set_env("EWOK_AI_API_KEY", "sk-tui-switch");
    let mut h_auto = MockHttp::new();
    h_auto.push_sse(&sse_wrap(&[
        sse_one_delta(r#"{"reasoning_content":"hidden on non tty"}"#, ""),
        sse_one_delta(r#"{"content":"OK"}"#, "stop"),
    ]));
    assert_eq!(
        run_cli(&mut p_auto, &mut h_auto, &["ask", "hi"]),
        0,
        "stderr={}",
        p_auto.stderr_str()
    );
    assert_eq!(p_auto.stdout_str(), "OK\n");
    assert_eq!(p_auto.stderr_str(), "");

    // Auto mode on TTY respects EWOK_AI_THINKING=0, while --thinking overrides it and forces stderr output.
    let mut p_off = MemPlatform::new();
    p_off.stderr_tty = true;
    p_off.set_env("EWOK_AI_THINKING", "0");
    p_off.set_env("EWOK_AI_API_KEY", "sk-tui-switch");
    let mut h_off = MockHttp::new();
    h_off.push_sse(&sse_wrap(&[
        sse_one_delta(r#"{"reasoning_content":"must stay hidden"}"#, ""),
        sse_one_delta(r#"{"content":"OK"}"#, "stop"),
    ]));
    assert_eq!(
        run_cli(&mut p_off, &mut h_off, &["ask", "hi"]),
        0,
        "stderr={}",
        p_off.stderr_str()
    );
    assert_eq!(p_off.stderr_str(), "");

    let mut p_force = MemPlatform::new();
    p_force.set_env("EWOK_AI_THINKING", "0");
    p_force.set_env("EWOK_AI_API_KEY", "sk-tui-switch");
    let mut h_force = MockHttp::new();
    h_force.push_sse(&sse_wrap(&[
        sse_one_delta(r#"{"reasoning_content":"forced preview text"}"#, ""),
        sse_one_delta(r#"{"content":"OK"}"#, "stop"),
    ]));
    assert_eq!(
        run_cli(&mut p_force, &mut h_force, &["ask", "--thinking", "hi"]),
        0,
        "stderr={}",
        p_force.stderr_str()
    );
    assert!(p_force.stderr_str().contains("forced preview text"));

    // Full mode shows reasoning beyond the preview head/tail limit without the preview marker.
    let mut p_full = MemPlatform::new();
    p_full.set_env("EWOK_AI_API_KEY", "sk-tui-switch");
    let long_reasoning = "abcdefgh".repeat(1000);
    let mut h_full = MockHttp::new();
    h_full.push_sse(&sse_wrap(&[
        sse_one_delta(
            &alloc::format!(
                "{{\"reasoning_content\":{}}}",
                json::quote_string(&long_reasoning)
            ),
            "",
        ),
        sse_one_delta(r#"{"content":"OK"}"#, "stop"),
    ]));
    assert_eq!(
        run_cli(&mut p_full, &mut h_full, &["ask", "--thinking-full", "hi"]),
        0,
        "stderr={}",
        p_full.stderr_str()
    );
    assert!(p_full.stderr_str().contains(&"abcdefgh".repeat(1000)));
    assert!(!p_full.stderr_str().contains("(preview)"));

    // Truncated SSE exits 3, leaves stdout clean, and never leaks the key through streamed TUI stderr.
    let key = "sk-truncated-tui";
    let mut p_err = MemPlatform::new();
    p_err.stderr_tty = true;
    p_err.set_env("EWOK_AI_API_KEY", key);
    let mut h_err = MockHttp::new();
    let clean_partial = alloc::format!(
        "data: {}\n\n",
        sse_one_delta(
            &alloc::format!("{{\"reasoning_content\":\"partial {}\"}}", key),
            ""
        )
    );
    h_err.push_sse(&clean_partial);
    assert_eq!(
        run_cli(&mut p_err, &mut h_err, &["ask", "--mode", "shell", "hi"]),
        3
    );
    assert_eq!(p_err.stdout_str(), "");
    assert_no_key_leak(&p_err, key);
}

#[test]
fn tui_progress_redacts_partial_secret_at_buffer_and_delta_boundary() {
    let key = "sk_boundary_partial_secret_1234567890";
    let klen = key.len();
    let buf_cap = 262_144usize;
    // Position a key so old code committed its first K-1 bytes into the capped buffer before redacting.
    let prefix_chars = buf_cap - (klen - 1);
    let split_at = klen - 3;

    let mut p = MemPlatform::new();
    p.stderr_tty = true;
    let mut progress = TuiProgress::new(&p, ThinkingMode::Preview, key);
    progress.on_event(
        &mut p,
        &AgentEvent::ModelStarted {
            step: 1,
            max_steps: 4,
        },
    );
    progress.on_event(
        &mut p,
        &AgentEvent::ReasoningDelta(alloc::format!(
            "{}{}",
            "a".repeat(prefix_chars),
            &key[..split_at]
        )),
    );
    progress.on_event(
        &mut p,
        &AgentEvent::ReasoningDelta(key[split_at..].to_string()),
    );
    progress.on_event(&mut p, &AgentEvent::ModelFinished);
    progress.finish(&mut p);

    let stderr = p.stderr_str();
    assert!(
        !stderr.contains(&key[..key.len() - 2]),
        "no near-complete key prefix may survive buffer truncation"
    );
    assert!(
        !stderr.contains(key),
        "full API key must never appear in TTY stderr"
    );
    assert!(
        stderr.contains("[thinking]"),
        "thinking block should still render around redaction"
    );

    // Also cover a short key split across two deltas (must be redacted once reassembled).
    let mut p2 = MemPlatform::new();
    p2.stderr_tty = true;
    let mut progress2 = TuiProgress::new(&p2, ThinkingMode::Preview, key);
    progress2.on_event(
        &mut p2,
        &AgentEvent::ModelStarted {
            step: 1,
            max_steps: 4,
        },
    );
    progress2.on_event(
        &mut p2,
        &AgentEvent::ReasoningDelta("prefix ".to_string() + &key[..10]),
    );
    progress2.on_event(&mut p2, &AgentEvent::ReasoningDelta(key[10..].to_string()));
    progress2.on_event(&mut p2, &AgentEvent::ModelFinished);
    let stderr2 = p2.stderr_str();
    assert!(
        stderr2.contains("prefix ***"),
        "cross-delta key should be redacted after final flush: {}",
        stderr2
    );
    assert!(!stderr2.contains(key));
}

#[test]
fn tui_live_tracker_matches_canonical_trimmed_preamble_and_stops_after_error() {
    let tail = alloc::format!(
        "data: {}\r\n\r\ndata: {}\r\n\r\ndata: [DONE]\r\n\r\n",
        sse_one_delta(r#"{"reasoning_content":"A"}"#, ""),
        sse_one_delta(r#"{"reasoning_content":"B"}"#, "")
    );
    for preamble in [" ", " \r\n\t", "\u{3000}\u{FEFF}", " \u{3000}\u{FEFF} "] {
        let sse = alloc::format!("{}{}", preamble, tail);
        // Canonical strips one leading trim + one BOM only; a space after BOM makes line 1 non-`data:` in parse_sse too.
        let expected_first = if preamble.ends_with(' ') && preamble.contains('\u{FEFF}') {
            "B"
        } else {
            "AB"
        };
        for split in 1..sse.len() {
            let mut h = MockHttp::new();
            h.push_chunks(
                200,
                0,
                alloc::vec![
                    sse.as_bytes()[..split].to_vec(),
                    sse.as_bytes()[split..].to_vec()
                ],
            );
            let mut ad = make_openai_adapter("sk-pre");
            let mut got = String::new();
            let mut cb = |ev: LlmEvent| match ev {
                LlmEvent::ReasoningDelta(t) => got.push_str(&t),
            };
            let r = ad
                .complete_with_events(
                    &mut h,
                    &[Message::user("hi")],
                    &[],
                    &default_opts(),
                    &mut cb,
                )
                .unwrap();
            assert_eq!(r.reasoning, expected_first);
            assert_eq!(got, r.reasoning, "preamble {:?} split {}", preamble, split);
        }
    }

    // Canonical stops at [DONE] after leading trim; live must not emit trailing reasoning events either.
    let done_sse = alloc::format!(
        "   data: [DONE]\r\n\r\ndata: {}\r\n\r\n",
        sse_one_delta(r#"{"reasoning_content":"AFTER_DONE"}"#, "")
    );
    let mut hd = MockHttp::new();
    hd.push_sse(&done_sse);
    let mut ad = make_openai_adapter("sk-pre");
    let mut after_done = String::new();
    let mut cb_d = |ev: LlmEvent| match ev {
        LlmEvent::ReasoningDelta(t) => after_done.push_str(&t),
    };
    let rd = ad
        .complete_with_events(
            &mut hd,
            &[Message::user("hi")],
            &[],
            &default_opts(),
            &mut cb_d,
        )
        .unwrap();
    assert_eq!(rd.reasoning, "");
    assert_eq!(after_done, "");

    // A non-null API error event aborts canonical parsing; live callbacks must not deliver later reasoning.
    let err_sse = alloc::format!(
        "data: {{\"error\":{{\"message\":\"upstream bad\"}}}}\n\ndata: {}\n\ndata: [DONE]\n\n",
        sse_one_delta(r#"{"reasoning_content":"AFTER_ERROR"}"#, "")
    );
    let mut he = MockHttp::new();
    he.push_sse(&err_sse);
    let mut ade = make_openai_adapter("sk-pre");
    let mut after_err = String::new();
    let mut cb_e = |ev: LlmEvent| match ev {
        LlmEvent::ReasoningDelta(t) => after_err.push_str(&t),
    };
    assert!(ade
        .complete_with_events(
            &mut he,
            &[Message::user("hi")],
            &[],
            &default_opts(),
            &mut cb_e
        )
        .is_err());
    assert_eq!(after_err, "");
}

#[test]
fn chat_thinking_flags_are_honored_on_tty_and_non_tty() {
    let mut p_tty = MemPlatform::new();
    p_tty.stderr_tty = true;
    p_tty.set_env("EWOK_AI_API_KEY", "sk-chat-tui");
    p_tty.stdin_data = b"hello\nexit\n".to_vec();
    let mut h1 = MockHttp::new();
    h1.push_sse(&sse_wrap(&[
        sse_one_delta(r#"{"reasoning_content":"chat thinking hidden"}"#, ""),
        sse_one_delta(r#"{"content":"CHAT_OK"}"#, "stop"),
    ]));
    assert_eq!(run_cli(&mut p_tty, &mut h1, &["chat", "--no-thinking"]), 0);
    assert_eq!(p_tty.stderr_str(), "");
    assert!(p_tty.stdout_str().contains("CHAT_OK"));

    let mut p_force = MemPlatform::new();
    p_force.set_env("EWOK_AI_API_KEY", "sk-chat-tui");
    p_force.stdin_data = b"hello\nexit\n".to_vec();
    let mut h2 = MockHttp::new();
    h2.push_sse(&sse_wrap(&[
        sse_one_delta(r#"{"reasoning_content":"chat forced thinking"}"#, ""),
        sse_one_delta(r#"{"content":"CHAT_OK"}"#, "stop"),
    ]));
    assert_eq!(run_cli(&mut p_force, &mut h2, &["chat", "--thinking"]), 0);
    assert!(p_force.stderr_str().contains("chat forced thinking"));
}
