//! Host platform and HTTP client tests (permissions, symlinks, atomic replace, redirects, timeout, abort).

use super::http::LinuxHttpClient;
use super::platform::LinuxPlatform;
use ai_core::http::{HttpClient, HttpRequest};
use ai_core::platform::Platform;
use ai_core::AiError;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("ai-linux-m4-{}-{}-{}", tag, std::process::id(), n));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, rel: &str) -> String {
        self.path.join(rel).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn mode_of(path: &str) -> u32 {
    fs::metadata(path).unwrap().mode() & 0o777
}

fn set_mode(path: &str, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

#[test]
fn platform_permissions_and_atomic_replace() {
    let d = TempDir::new("perm");
    let mut p = LinuxPlatform::new();

    let base = d.join("home_like");
    p.mkdirs_0700(&base).unwrap();
    assert_eq!(mode_of(&base), 0o700);

    let outer = d.join("outer");
    p.mkdirs_0700(&outer).unwrap();
    set_mode(&outer, 0o755);
    let nested = format!("{}/a/b", outer);
    p.mkdirs_0700(&nested).unwrap();
    assert_eq!(mode_of(&nested), 0o700);
    assert_eq!(
        mode_of(&format!("{outer}/a")),
        0o700,
        "newly created intermediate directories should also be 0700"
    );
    assert_eq!(
        mode_of(&outer),
        0o755,
        "parent directory permissions should not be modified"
    );

    let pre_mid = format!("{}/mid", outer);
    fs::create_dir(&pre_mid).unwrap();
    set_mode(&pre_mid, 0o750);
    let deep = format!("{pre_mid}/x/y");
    p.mkdirs_0700(&deep).unwrap();
    assert_eq!(
        mode_of(&pre_mid),
        0o750,
        "pre-existing intermediate ancestor directory permissions should not be modified"
    );
    assert_eq!(mode_of(&format!("{pre_mid}/x")), 0o700);
    assert_eq!(mode_of(&deep), 0o700);
    assert_eq!(mode_of(&outer), 0o755);

    let ai_dir = format!("{}/.ai", outer);
    fs::create_dir(&ai_dir).unwrap();
    set_mode(&ai_dir, 0o755);
    p.mkdirs_0700(&ai_dir).unwrap();
    assert_eq!(
        mode_of(&ai_dir),
        0o700,
        "pre-existing .ai directory should be tightened to 0700"
    );
    set_mode(&ai_dir, 0o755);
    p.mkdirs_0700(&format!("{ai_dir}/sessions")).unwrap();
    assert_eq!(
        mode_of(&ai_dir),
        0o700,
        "creating a subdirectory of .ai should also tighten permissions on .ai itself"
    );
    assert_eq!(mode_of(&format!("{ai_dir}/sessions")), 0o700);
    assert_eq!(
        mode_of(&outer),
        0o755,
        "permissions of regular ancestors outside .ai remain unchanged"
    );

    let target = d.join("state.jsonl");
    fs::write(&target, b"old-content").unwrap();
    set_mode(&target, 0o644);
    let stale_tmp = format!("{}.tmp", target);
    fs::write(&stale_tmp, b"stale-tmp").unwrap();
    set_mode(&stale_tmp, 0o666);

    p.write_file_0600(&target, b"new-content").unwrap();
    assert_eq!(p.read_file(&target, 1024).unwrap(), b"new-content");
    assert_eq!(p.file_mode(&target).unwrap(), 0o600);
    assert_eq!(mode_of(&target), 0o600);
    // write_file_0600 now uses a unique temporary name and never touches a pre-existing legacy ".tmp" path
    assert_eq!(fs::read(&stale_tmp).unwrap(), b"stale-tmp");
    assert_eq!(mode_of(&stale_tmp), 0o666);

    p.append_file_0600(&target, b"|appended").unwrap();
    assert_eq!(p.read_file(&target, 1024).unwrap(), b"new-content|appended");
    assert_eq!(p.file_mode(&target).unwrap(), 0o600);

    let loose = d.join("loose.log");
    fs::write(&loose, b"aa").unwrap();
    set_mode(&loose, 0o666);
    p.append_file_0600(&loose, b"bb").unwrap();
    assert_eq!(fs::read(&loose).unwrap(), b"aabb");
    assert_eq!(
        mode_of(&loose),
        0o600,
        "permissive mode of an existing file should also be tightened to 0600"
    );

    let created_append = d.join("brand_new.log");
    p.append_file_0600(&created_append, b"xyz").unwrap();
    assert_eq!(mode_of(&created_append), 0o600);
}

#[test]
fn platform_rejects_symlinks_and_uses_unique_tmp() {
    use std::os::unix::fs::symlink;

    let d = TempDir::new("symlink");
    let mut p = LinuxPlatform::new();
    let dir = d.join("work");
    p.mkdirs_0700(&dir).unwrap();

    // Victim file outside the allowed tree
    let victim = d.join("victim.txt");
    fs::write(&victim, b"secret-victim").unwrap();
    set_mode(&victim, 0o644);

    // 1. Pre-created legacy "target.tmp -> victim" must not be followed or overwritten
    let target = d.join("state.jsonl");
    let stale_tmp = format!("{}.tmp", target);
    symlink(&victim, &stale_tmp).unwrap();
    p.write_file_0600(&target, b"new-data").unwrap();
    assert_eq!(fs::read(&victim).unwrap(), b"secret-victim");
    assert_eq!(mode_of(&victim), 0o644);
    assert_eq!(
        fs::read_link(&stale_tmp).unwrap().to_string_lossy(),
        victim.as_str(),
        "legacy .tmp symlink must remain untouched"
    );

    // 2. Final target symlink: write/append/read/stat/list all reject and leave victim unchanged
    let sym_file = format!("{}/link.jsonl", dir);
    symlink(&victim, &sym_file).unwrap();
    assert!(p.write_file_0600(&sym_file, b"pwned").is_err());
    assert!(p.append_file_0600(&sym_file, b"pwned").is_err());
    assert!(p.read_file(&sym_file, 1024).is_err());
    assert!(p.file_mode(&sym_file).is_err());
    assert!(p.is_symlink(&sym_file));
    assert_eq!(fs::read(&victim).unwrap(), b"secret-victim");
    assert_eq!(mode_of(&victim), 0o644);

    // 3. Directory symlink: list_dir/mkdirs/read through link component all reject
    let sym_dir = d.join("linkdir");
    symlink(d.path.join("work"), &sym_dir).unwrap();
    let via_link = format!("{}/file.txt", sym_dir);
    fs::write(format!("{}/file.txt", dir), b"inside").unwrap();
    assert!(p.list_dir(&sym_dir).is_err());
    assert!(p.read_file(&via_link, 1024).is_err());
    assert!(p.mkdirs_0700(&format!("{}/nested", sym_dir)).is_err());
    assert!(!PathBuf::from(format!("{}/nested", dir)).exists());

    // 4. .ai symlink ancestor must not be used by mkdirs_0700 or write_file_0600
    let ai_target = d.join("victim_dir");
    fs::create_dir(&ai_target).unwrap();
    set_mode(&ai_target, 0o755);
    let home = d.join("home");
    p.mkdirs_0700(&home).unwrap();
    let ai_link = format!("{}/.ai", home);
    symlink(&ai_target, &ai_link).unwrap();
    assert!(p.mkdirs_0700(&format!("{}/sessions", ai_link)).is_err());
    assert!(p
        .append_file_0600(&format!("{}/audit.jsonl", ai_link), b"{}\n")
        .is_err());
    assert_eq!(mode_of(&ai_target), 0o755);
    assert!(!PathBuf::from(format!("{}/audit.jsonl", ai_target)).exists());

    // 5. Unique temporary files: repeated writes leave no .tmp.* residue
    for i in 0..3 {
        p.write_file_0600(&target, format!("round-{i}").as_bytes())
            .unwrap();
    }
    assert_eq!(fs::read(&target).unwrap(), b"round-2");
    let leftovers: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp."))
        .collect();
    assert!(
        leftovers.is_empty(),
        "unexpected tmp leftovers: {:?}",
        leftovers
    );
}

#[test]
fn platform_read_limit_list_dir_rename_and_env() {
    let d = TempDir::new("io");
    let mut p = LinuxPlatform::new();
    let dir = d.join("listdir");
    p.mkdirs_0700(&dir).unwrap();

    let f1 = format!("{}/f1.txt", dir);
    let f2 = format!("{}/f2.txt", dir);
    p.write_file_0600(&f1, &[b'a'; 128]).unwrap();
    p.write_file_0600(&f2, b"b").unwrap();

    assert_eq!(p.read_file(&f1, 128).unwrap().len(), 128);
    assert!(matches!(p.read_file(&f1, 127), Err(AiError::Io(_))));
    assert!(matches!(
        p.read_file(&d.join("missing"), 100),
        Err(AiError::Io(_))
    ));

    let mut entries = p.list_dir(&dir).unwrap();
    entries.sort();
    assert_eq!(entries, vec!["f1.txt".to_string(), "f2.txt".to_string()]);
    assert!(
        matches!(p.list_dir(&f1), Err(AiError::Io(_))),
        "a regular file should return Err"
    );
    assert!(p.list_dir(&d.join("no_such_dir")).is_err());

    let moved = format!("{}/moved.txt", dir);
    p.rename(&f2, &moved).unwrap();
    assert!(p.file_mode(&f2).is_err());
    assert_eq!(p.read_file(&moved, 10).unwrap(), b"b");

    assert_eq!(
        p.getcwd().unwrap(),
        std::env::current_dir().unwrap().to_string_lossy()
    );
    assert_eq!(p.getenv("A=B"), None);
    assert_eq!(p.getenv("A\0B"), None);
    assert_eq!(p.getenv(""), None);

    static ENV_CTR: AtomicU64 = AtomicU64::new(0);
    let key = format!(
        "AI_LINUX_M4_TEST_ENV_{}_{}",
        std::process::id(),
        ENV_CTR.fetch_add(1, Ordering::Relaxed)
    );
    std::env::set_var(&key, "env-value-ok");
    assert_eq!(p.getenv(&key).as_deref(), Some("env-value-ok"));
    std::env::remove_var(&key);
    assert_eq!(p.getenv(&key), None);

    let mut b1 = [0u8; 32];
    let mut b2 = [0u8; 32];
    p.entropy(&mut b1).unwrap();
    p.entropy(&mut b2).unwrap();
    assert_ne!(b1, [0u8; 32]);
    assert_ne!(b1, b2, "two entropy reads should differ");

    let t0 = p.time_ms();
    p.sleep_ms(15).unwrap();
    let t1 = p.time_ms();
    assert!(
        t1 >= t0 + 5,
        "time should advance after sleep_ms: {} -> {}",
        t0,
        t1
    );
}

struct Received {
    method: String,
    path: String,
    head: String,
    body: Vec<u8>,
}

struct MockServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    received: Arc<Mutex<Vec<Received>>>,
    handle: Option<JoinHandle<()>>,
}

impl MockServer {
    fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    fn snapshot(&self) -> Vec<(String, String, String, Vec<u8>)> {
        let guard = self.received.lock().unwrap();
        guard
            .iter()
            .map(|r| {
                (
                    r.method.clone(),
                    r.path.clone(),
                    r.head.clone(),
                    r.body.clone(),
                )
            })
            .collect()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn spawn_server<F>(handler: F) -> MockServer
where
    F: Fn(usize, &str) -> (Vec<Vec<u8>>, u64) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let received: Arc<Mutex<Vec<Received>>> = Arc::new(Mutex::new(Vec::new()));

    let stop_bg = Arc::clone(&stop);
    let received_bg = Arc::clone(&received);
    let handle = thread::spawn(move || {
        let mut conn_idx = 0usize;
        while !stop_bg.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).ok();
                    stream.set_read_timeout(Some(Duration::from_secs(3))).ok();
                    stream.set_write_timeout(Some(Duration::from_secs(3))).ok();
                    if let Some(req) = read_request(&mut stream) {
                        let idx = conn_idx;
                        conn_idx += 1;
                        let path = req.path.clone();
                        received_bg.lock().unwrap().push(req);
                        let (segments, delay_ms) = handler(idx, &path);
                        for (i, seg) in segments.iter().enumerate() {
                            if i > 0 && delay_ms > 0 {
                                thread::sleep(Duration::from_millis(delay_ms));
                            }
                            if stream.write_all(seg).is_err() {
                                break;
                            }
                            let _ = stream.flush();
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    });

    MockServer {
        addr,
        stop,
        received,
        handle: Some(handle),
    }
}

fn read_request(stream: &mut TcpStream) -> Option<Received> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if buf.len() > 128 * 1024 {
            return None;
        }
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        match stream.read(&mut tmp) {
            Ok(0) => return None,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    while buf.len() < header_end + content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let end = (header_end + content_length).min(buf.len());
    let body = buf[header_end..end].to_vec();

    Some(Received {
        method,
        path,
        head,
        body,
    })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn chunked_segments(chunks: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut first = b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        .to_vec();
    if let Some(c0) = chunks.first() {
        first.extend_from_slice(format!("{:x}\r\n", c0.len()).as_bytes());
        first.extend_from_slice(c0);
        first.extend_from_slice(b"\r\n");
    }
    out.push(first);
    for c in &chunks[1..] {
        let mut seg = format!("{:x}\r\n", c.len()).into_bytes();
        seg.extend_from_slice(c);
        seg.extend_from_slice(b"\r\n");
        out.push(seg);
    }
    out.push(b"0\r\n\r\n".to_vec());
    out
}

fn make_req(url: String, timeout_ms: u64) -> HttpRequest {
    HttpRequest {
        url,
        headers: vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            (
                "Authorization".to_string(),
                "Bearer sk-test-DO-NOT-LEAK-123456".to_string(),
            ),
        ],
        body: br#"{"stream":true}"#.to_vec(),
        timeout_ms,
    }
}

#[test]
fn http_200_chunked_full_body_and_headers() {
    let c1 = b"data: first-part\n\n".to_vec();
    let c2 = b"data: second-part\n\n".to_vec();
    let c3 = b"data: third-part\n\n".to_vec();
    let server =
        spawn_server(move |_, _| (chunked_segments(&[c1.clone(), c2.clone(), c3.clone()]), 50));

    let mut h = LinuxHttpClient::new();
    let req = make_req(server.url("/v1/chat/completions"), 5000);
    let mut got = Vec::new();
    let mut calls = 0usize;
    let resp = h
        .post(&req, &mut |b| {
            calls += 1;
            got.extend_from_slice(b);
            true
        })
        .expect("200 chunked should succeed");

    assert_eq!(resp.status, 200);
    assert_eq!(resp.error_code, 0);
    assert_eq!(
        got,
        b"data: first-part\n\ndata: second-part\n\ndata: third-part\n\n"
    );
    assert!(
        calls >= 2,
        "streaming data should reach on_chunk in multiple calls, got {}",
        calls
    );

    let snapshot = server.snapshot();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].0, "POST");
    assert_eq!(snapshot[0].1, "/v1/chat/completions");
    assert!(snapshot[0]
        .2
        .to_ascii_lowercase()
        .contains("content-type: application/json"));
    assert!(snapshot[0].2.contains("Bearer sk-test-DO-NOT-LEAK-123456"));
    assert_eq!(snapshot[0].3, req.body);
}

#[test]
fn http_abort_on_second_chunk_returns_ok() {
    let chunks = vec![
        vec![b'a'; 16 * 1024],
        vec![b'b'; 16 * 1024],
        vec![b'c'; 16 * 1024],
    ];
    let total_len: usize = chunks.iter().map(|c| c.len()).sum();
    let server = spawn_server(move |_, _| (chunked_segments(&chunks), 60));

    let mut h = LinuxHttpClient::new();
    let req = make_req(server.url("/stream"), 5000);
    let mut got = Vec::new();
    let mut calls = 0usize;
    let resp = h
        .post(&req, &mut |b| {
            calls += 1;
            got.extend_from_slice(b);
            calls < 2
        })
        .expect("an explicit abort should return Ok normally");

    assert_eq!(resp.status, 200);
    assert_eq!(resp.error_code, 0);
    assert_eq!(
        calls, 2,
        "on_chunk must not be called again after returning false"
    );
    assert!(
        got.len() < total_len,
        "bytes received after abort should be less than the full response"
    );
}

#[test]
fn http_status_404_and_500_return_http_err_without_secret() {
    let server = spawn_server(|_, path| {
        let status_line = if path == "/404" {
            "HTTP/1.1 404 Not Found\r\n"
        } else {
            "HTTP/1.1 500 Internal Server Error\r\n"
        };
        (
            vec![format!(
                "{}Content-Length: 11\r\nConnection: close\r\n\r\nerror-body\n",
                status_line
            )
            .into_bytes()],
            0,
        )
    });

    let mut h = LinuxHttpClient::new();
    for path in ["/404", "/500"] {
        let req = make_req(server.url(path), 3000);
        let err = h
            .post(&req, &mut |_| true)
            .expect_err("4xx/5xx must return Err");
        match err {
            AiError::Http(msg) => {
                assert!(
                    !msg.contains("sk-test-DO-NOT-LEAK-123456"),
                    "error message leaked the key: {}",
                    msg
                );
                let code_str = &path[1..];
                assert!(
                    msg.contains(code_str),
                    "error message should contain the status code: {}",
                    msg
                );
            }
            other => panic!("expected AiError::Http, got {:?}", other),
        }
    }
}

#[test]
fn http_302_307_308_redirects_not_followed() {
    let server = spawn_server(|_, path| {
        if path == "/redirect_target" {
            return (
                vec![
                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nok!\n"
                        .to_vec(),
                ],
                0,
            );
        }
        let code = match path {
            "/302" => 302,
            "/307" => 307,
            _ => 308,
        };
        (
            vec![format!(
                "HTTP/1.1 {} Found\r\nLocation: /redirect_target\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                code
            )
            .into_bytes()],
            0,
        )
    });

    let mut h = LinuxHttpClient::new();
    for path in ["/302", "/307", "/308"] {
        let req = make_req(server.url(path), 3000);
        let res = h.post(&req, &mut |_| true);
        assert!(
            matches!(res, Err(AiError::Http(_))),
            "{} redirect must not be treated as success, got {:?}",
            path,
            res
        );
    }

    let snapshot = server.snapshot();
    let paths: Vec<&str> = snapshot.iter().map(|r| r.1.as_str()).collect();
    assert_eq!(
        snapshot.len(),
        3,
        "redirect target should not receive any requests: {:?}",
        paths
    );
    assert_eq!(paths, vec!["/302", "/307", "/308"]);
    assert!(!paths.contains(&"/redirect_target"));
}

#[test]
fn http_timeout_returns_http_err() {
    let server = spawn_server(|_, _| {
        thread::sleep(Duration::from_millis(700));
        (
            vec![b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nlate".to_vec()],
            0,
        )
    });

    let mut h = LinuxHttpClient::new();
    let req = make_req(server.url("/slow"), 150);
    let start = Instant::now();
    let res = h.post(&req, &mut |_| true);
    let elapsed = start.elapsed();

    assert!(
        matches!(res, Err(AiError::Http(_))),
        "timeout should return an Http error"
    );
    assert!(
        elapsed < Duration::from_millis(3000),
        "timeout did not take effect within the expected time: {:?}",
        elapsed
    );
}
