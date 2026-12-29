//! Test-only: pure in-memory `Platform` and scriptable `HttpClient` (zero filesystem/network access).

use crate::http::{HttpClient, HttpRequest, HttpResponse};
use crate::pathutil::normalize_path;
use crate::platform::Platform;
use crate::types::AiError;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

static MEM_TMP_SEQ: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

pub struct MemPlatform {
    pub files: BTreeMap<String, Vec<u8>>,
    pub file_modes: BTreeMap<String, u32>,
    pub dirs: BTreeMap<String, u32>,
    pub env: BTreeMap<String, String>,
    pub cwd: String,
    pub stdin_data: Vec<u8>,
    pub stdin_tty: bool,
    pub stderr_tty: bool,
    pub stdin_pos: usize,
    pub stdin_reads: usize,
    pub stdin_chunk_limit: Option<usize>,
    pub stdin_err: bool,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub now_ms: Cell<u64>,
    pub read_paths: RefCell<Vec<String>>,
    pub renames: Vec<(String, String)>,
    pub mkdir_paths: Vec<String>,
    pub truncate_read_at_max: bool,
    pub fail_append_paths: Vec<String>,
    pub symlinks: BTreeSet<String>,
    pub echo_events: Vec<bool>,
    pub klog_events: Vec<String>,
}

impl Default for MemPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl MemPlatform {
    pub fn new() -> Self {
        let mut env = BTreeMap::new();
        env.insert("HOME".to_string(), "/home/root".to_string());
        env.insert("PATH".to_string(), "/bin:/usr/bin".to_string());
        let mut p = Self {
            files: BTreeMap::new(),
            file_modes: BTreeMap::new(),
            dirs: BTreeMap::new(),
            env,
            cwd: "/home/root".to_string(),
            stdin_data: Vec::new(),
            stdin_tty: false,
            stderr_tty: false,
            stdin_pos: 0,
            stdin_reads: 0,
            stdin_chunk_limit: None,
            stdin_err: false,
            stdout: Vec::new(),
            stderr: Vec::new(),
            now_ms: Cell::new(1_700_000_000_000),
            read_paths: RefCell::new(Vec::new()),
            renames: Vec::new(),
            mkdir_paths: Vec::new(),
            truncate_read_at_max: false,
            fail_append_paths: Vec::new(),
            symlinks: BTreeSet::new(),
            echo_events: Vec::new(),
            klog_events: Vec::new(),
        };
        p.dirs.insert("/".to_string(), 0o755);
        p.mkdirs_0700("/home/root").unwrap();
        p
    }

    pub fn norm(&self, path: &str) -> String {
        normalize_path(path, &self.cwd)
    }

    pub fn set_file(&mut self, path: &str, content: &str, mode: u32) {
        let abs = self.norm(path);
        let parent = parent_dir(&abs);
        self.mkdirs_0700(&parent).unwrap();
        self.files.insert(abs.clone(), content.as_bytes().to_vec());
        self.file_modes.insert(abs, mode);
    }

    pub fn set_bytes(&mut self, path: &str, content: &[u8], mode: u32) {
        let abs = self.norm(path);
        let parent = parent_dir(&abs);
        self.mkdirs_0700(&parent).unwrap();
        self.files.insert(abs.clone(), content.to_vec());
        self.file_modes.insert(abs, mode);
    }

    pub fn set_env(&mut self, key: &str, val: &str) {
        self.env.insert(key.to_string(), val.to_string());
    }

    pub fn unset_env(&mut self, key: &str) {
        self.env.remove(key);
    }

    /// Register an absolute normalized path as a symbolic link for symlink-rejection tests.
    pub fn add_symlink(&mut self, path: &str) {
        let abs = self.norm(path);
        self.symlinks.insert(abs);
    }

    /// True when `abs` or any of its existing path components is registered as a symlink.
    fn path_has_symlink(&self, abs: &str) -> bool {
        let mut cur = String::new();
        for seg in abs.split('/').filter(|s| !s.is_empty()) {
            cur.push('/');
            cur.push_str(seg);
            if self.symlinks.contains(&cur) {
                return true;
            }
        }
        false
    }

    pub fn set_stdin(&mut self, data: &str) {
        self.stdin_data = data.as_bytes().to_vec();
        self.stdin_pos = 0;
        self.stdin_reads = 0;
    }

    pub fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    pub fn stderr_str(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }

    pub fn file_str(&self, path: &str) -> Option<String> {
        let abs = self.norm(path);
        self.files
            .get(&abs)
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }

    pub fn mode_of(&self, path: &str) -> Option<u32> {
        let abs = self.norm(path);
        self.file_modes
            .get(&abs)
            .or_else(|| self.dirs.get(&abs))
            .copied()
    }
}

pub fn parent_dir(abs: &str) -> String {
    match abs.rfind('/') {
        Some(0) => "/".to_string(),
        Some(pos) => abs[..pos].to_string(),
        None => "/".to_string(),
    }
}

impl Platform for MemPlatform {
    fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        self.read_paths.borrow_mut().push(abs.clone());
        match self.files.get(&abs) {
            Some(data) => {
                if self.truncate_read_at_max {
                    let n = core::cmp::min(data.len(), max_bytes);
                    Ok(data[..n].to_vec())
                } else if data.len() > max_bytes {
                    Err(AiError::Io(alloc::format!(
                        "file {} exceeds max_bytes {}",
                        abs,
                        max_bytes
                    )))
                } else {
                    Ok(data.clone())
                }
            }
            None => Err(AiError::Io(alloc::format!("file not found: {}", abs))),
        }
    }

    fn write_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        let seq = MEM_TMP_SEQ.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let tmp = alloc::format!("{}.tmp.{}", abs, seq);
        let parent = parent_dir(&abs);
        self.mkdirs_0700(&parent)?;
        self.files.insert(tmp.clone(), data.to_vec());
        self.file_modes.insert(tmp.clone(), 0o600);
        self.rename(&tmp, &abs)?;
        self.file_modes.insert(abs, 0o600);
        Ok(())
    }

    fn append_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        if self.fail_append_paths.iter().any(|p| p == &abs) {
            return Err(AiError::Io("simulated append failure".to_string()));
        }
        let parent = parent_dir(&abs);
        self.mkdirs_0700(&parent)?;
        self.files
            .entry(abs.clone())
            .or_default()
            .extend_from_slice(data);
        self.file_modes.entry(abs).or_insert(0o600);
        Ok(())
    }

    fn mkdirs_0700(&mut self, path: &str) -> Result<(), AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        self.mkdir_paths.push(abs.clone());
        let mut cur = String::new();
        for seg in abs.split('/').filter(|s| !s.is_empty()) {
            cur.push('/');
            cur.push_str(seg);
            self.dirs.entry(cur.clone()).or_insert(0o700);
        }
        self.dirs.entry("/".to_string()).or_insert(0o700);
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<(), AiError> {
        let f = normalize_path(from, &self.cwd);
        let t = normalize_path(to, &self.cwd);
        match self.files.remove(&f) {
            Some(data) => {
                self.files.insert(t.clone(), data);
                if let Some(m) = self.file_modes.remove(&f) {
                    self.file_modes.insert(t.clone(), m);
                }
                self.renames.push((f, t));
                Ok(())
            }
            None => Err(AiError::Io(alloc::format!("rename source missing: {}", f))),
        }
    }

    fn list_dir(&self, path: &str) -> Result<Vec<String>, AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        if self.files.contains_key(&abs) {
            return Err(AiError::Io("not a directory".to_string()));
        }
        let prefix = if abs == "/" {
            "/".to_string()
        } else {
            alloc::format!("{}/", abs)
        };
        let mut names = BTreeSet::new();
        for key in self.files.keys().chain(self.dirs.keys()) {
            if let Some(rest) = key.strip_prefix(&prefix) {
                if !rest.is_empty() && !rest.contains('/') && rest != "." && rest != ".." {
                    names.insert(rest.to_string());
                }
            }
        }
        if names.is_empty() && !self.dirs.contains_key(&abs) {
            return Err(AiError::Io(alloc::format!("dir not found: {}", abs)));
        }
        Ok(names.into_iter().collect())
    }

    fn file_mode(&self, path: &str) -> Result<u32, AiError> {
        let abs = normalize_path(path, &self.cwd);
        if self.path_has_symlink(&abs) {
            return Err(AiError::Io(alloc::format!(
                "symbolic link component rejected: {}",
                abs
            )));
        }
        self.file_modes
            .get(&abs)
            .or_else(|| self.dirs.get(&abs))
            .copied()
            .ok_or_else(|| AiError::Io(alloc::format!("stat failed: {}", abs)))
    }

    fn is_symlink(&self, path: &str) -> bool {
        let abs = normalize_path(path, &self.cwd);
        self.path_has_symlink(&abs)
    }

    fn getcwd(&self) -> Result<String, AiError> {
        Ok(self.cwd.clone())
    }

    fn getenv(&self, key: &str) -> Option<String> {
        self.env.get(key).cloned()
    }

    fn time_ms(&self) -> u64 {
        let t = self.now_ms.get();
        self.now_ms.set(t + 1);
        t
    }

    fn sleep_ms(&mut self, ms: u64) -> Result<(), AiError> {
        let cur = self.now_ms.get();
        self.now_ms.set(cur.saturating_add(ms));
        Ok(())
    }

    fn entropy(&mut self, buf: &mut [u8]) -> Result<(), AiError> {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(73) + 19) & 0xff) as u8;
        }
        Ok(())
    }

    fn set_stdin_echo(&mut self, enabled: bool) -> bool {
        self.echo_events.push(enabled);
        true
    }

    fn klog_summary(&mut self, msg: &str) {
        self.klog_events.push(msg.to_string());
    }

    fn is_stdin_tty(&self) -> bool {
        self.stdin_tty
    }

    fn is_stderr_tty(&self) -> bool {
        self.stderr_tty
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, AiError> {
        self.stdin_reads += 1;
        if self.stdin_err {
            return Err(AiError::Io("simulated stdin read error".to_string()));
        }
        if self.stdin_pos >= self.stdin_data.len() {
            return Ok(0);
        }
        let rem = self.stdin_data.len() - self.stdin_pos;
        let mut n = core::cmp::min(rem, buf.len());
        if let Some(lim) = self.stdin_chunk_limit {
            n = core::cmp::min(n, lim);
        }
        buf[..n].copy_from_slice(&self.stdin_data[self.stdin_pos..self.stdin_pos + n]);
        self.stdin_pos += n;
        Ok(n)
    }

    fn write_stdout(&mut self, data: &[u8]) -> Result<(), AiError> {
        self.stdout.extend_from_slice(data);
        Ok(())
    }

    fn write_stderr(&mut self, data: &[u8]) -> Result<(), AiError> {
        self.stderr.extend_from_slice(data);
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub enum HttpReply {
    Body {
        status: u16,
        error_code: i32,
        chunks: Vec<Vec<u8>>,
    },
    Fail(AiError),
}

#[derive(Default)]
pub struct MockHttp {
    pub queue: VecDeque<HttpReply>,
    pub requests: Vec<HttpRequest>,
    pub aborted_early: bool,
}

impl MockHttp {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_chunks(&mut self, status: u16, error_code: i32, chunks: Vec<Vec<u8>>) {
        self.queue.push_back(HttpReply::Body {
            status,
            error_code,
            chunks,
        });
    }

    pub fn push_sse(&mut self, body: &str) {
        self.push_chunks(200, 0, alloc::vec![body.as_bytes().to_vec()]);
    }

    pub fn push_sse_sizes(&mut self, body: &str, sizes: &[usize]) {
        assert!(!sizes.is_empty());
        let bytes = body.as_bytes();
        let mut chunks = Vec::new();
        let mut pos = 0usize;
        let mut idx = 0usize;
        while pos < bytes.len() {
            let sz = sizes[idx % sizes.len()].max(1);
            let end = core::cmp::min(pos + sz, bytes.len());
            chunks.push(bytes[pos..end].to_vec());
            pos = end;
            idx += 1;
        }
        self.push_chunks(200, 0, chunks);
    }

    pub fn push_status(&mut self, status: u16, body: &str) {
        self.push_chunks(status, 0, alloc::vec![body.as_bytes().to_vec()]);
    }

    pub fn push_error_code(&mut self, error_code: i32, body: &str) {
        self.push_chunks(200, error_code, alloc::vec![body.as_bytes().to_vec()]);
    }

    pub fn push_err(&mut self, err: AiError) {
        self.queue.push_back(HttpReply::Fail(err));
    }
}

impl HttpClient for MockHttp {
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError> {
        self.requests.push(req.clone());
        let reply = self.queue.pop_front().unwrap_or_else(|| {
            HttpReply::Fail(AiError::Http(
                "MockHttp queue is empty: unexpected extra request".to_string(),
            ))
        });
        match reply {
            HttpReply::Fail(e) => Err(e),
            HttpReply::Body {
                status,
                error_code,
                chunks,
            } => {
                let total = chunks.len();
                for (i, ch) in chunks.into_iter().enumerate() {
                    if !on_chunk(&ch) {
                        self.aborted_early = i + 1 < total;
                        break;
                    }
                }
                Ok(HttpResponse { status, error_code })
            }
        }
    }
}
