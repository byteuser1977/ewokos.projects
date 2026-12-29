//! `ai-ewokos`: EwokOS platform and tinyhttpsc-backed HTTP client for `ai-core`.
//!
//! Built as a `no_std` + `alloc` static library linked into `/bin/ai`; all OS
//! calls go through `shim.c` in this directory.

#![no_std]

extern crate alloc;

use ai_core::http::{HttpClient, HttpRequest, HttpResponse};
use ai_core::llm::redact_secret;
use ai_core::platform::Platform;
use ai_core::types::AiError;
use alloc::ffi::CString;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::ffi::{c_char, c_int, c_void, CStr};
use core::panic::PanicInfo;
use core::slice;
use core::sync::atomic::{AtomicU64, Ordering};

// Unique suffix counter for atomic write_file_0600 temporary file names (AUD-M3).
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct LibcAlloc;

// libc malloc/realloc are backed by trunk_malloc, which guarantees >=16-byte
// payload alignment (sufficient for Rust's default max_align_t layouts).

unsafe impl GlobalAlloc for LibcAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        malloc(layout.size()) as *mut u8
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        free(ptr as *mut c_void);
    }

    unsafe fn realloc(&self, ptr: *mut u8, _layout: Layout, new_size: usize) -> *mut u8 {
        realloc(ptr as *mut c_void, new_size) as *mut u8
    }
}

#[global_allocator]
static GLOBAL_ALLOC: LibcAlloc = LibcAlloc;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    unsafe {
        let msg = b"ai: panic\n";
        let mut off = 0usize;
        while off < msg.len() {
            let n = write(2, msg.as_ptr().add(off), msg.len() - off);
            if n <= 0 {
                break;
            }
            off += n as usize;
        }
        exit(1);
    }
}

type StreamReadCallback = unsafe extern "C" fn(*const c_char, c_int, *mut c_void) -> c_int;
type ReadStreamFn = unsafe extern "C" fn(*mut c_void, StreamReadCallback, *mut c_void) -> c_int;

extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn exit(status: c_int) -> !;
    fn close(fd: c_int) -> c_int;
    fn write(fd: c_int, buf: *const u8, count: usize) -> isize;
    fn getenv(name: *const c_char) -> *mut c_char;
    fn getpid() -> c_int;
    fn isatty(fd: c_int) -> c_int;
    fn ai_shim_set_stdin_echo(enabled: c_int) -> c_int;
    fn ai_shim_klog(msg: *const c_char);

    fn ai_shim_is_symlink(path: *const c_char) -> c_int;
    fn ai_shim_stat_mode(path: *const c_char, mode_out: *mut u32) -> c_int;
    fn ai_shim_chmod_0600(path: *const c_char) -> c_int;
    fn ai_shim_unlink(path: *const c_char) -> c_int;
    fn ai_shim_rename(from: *const c_char, to: *const c_char) -> c_int;
    fn ai_shim_open_read(path: *const c_char) -> c_int;
    fn ai_shim_open_write_0600(path: *const c_char, append: c_int) -> c_int;
    fn ai_shim_open_excl_0600(path: *const c_char) -> c_int;
    fn ai_shim_read_once(fd: c_int, buf: *mut c_void, len: usize) -> isize;
    fn ai_shim_write_all(fd: c_int, buf: *const c_void, len: usize) -> c_int;
    fn ai_shim_mkdir_p_0700(path: *const c_char, tighten_existing: c_int) -> c_int;
    fn ai_shim_list_dir(
        path: *const c_char,
        cb: unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int,
        user_data: *mut c_void,
    ) -> c_int;
    fn ai_shim_getcwd(buf: *mut c_char, size: usize) -> c_int;
    fn ai_shim_clock_realtime_ms(out_ms: *mut u64) -> c_int;
    fn ai_shim_sleep_ms(ms: u64) -> c_int;
    fn ai_shim_getentropy(buf: *mut c_void, len: usize) -> c_int;
    fn ai_shim_https_read_body_stream(
        read_stream_fn: ReadStreamFn,
        response: *mut c_void,
        cb: StreamReadCallback,
        user_data: *mut c_void,
    ) -> c_int;

    fn NewHttpsRequest(url: *const c_char) -> *mut c_void;
    fn HttpsRequestFree(request: *mut c_void);
    fn HttpsResponseFree(response: *mut c_void);
    fn HttpsRequestSetTimeout(request: *mut c_void, timeout_ms: c_int);
    fn HttpsRequestSetMaxRedirections(request: *mut c_void, max_redirections: c_int);
    fn HttpsRequestAddHeader(request: *mut c_void, key: *const c_char, value: *const c_char);
    fn HttpsRequestSendBodyStr(self_: *mut c_void, content: *mut c_char);
    fn HttpsRequestSetMethod(self_: *mut c_void, method: *const c_char);
    fn HttpsRequestFetch(request: *mut c_void) -> *mut c_void;
    fn HttpsResponseError(response: *mut c_void) -> bool;
    fn HttpsResponseGetErrorMsg(response: *mut c_void) -> *const c_char;
    fn HttpsResponseGetErrorCode(response: *mut c_void) -> c_int;
    fn HttpsResponseGetStatusCode(response: *mut c_void) -> c_int;
    fn HttpsResponseReadBodyStream(
        response: *mut c_void,
        callback: StreamReadCallback,
        user_data: *mut c_void,
    ) -> c_int;
}

fn io_err(msg: &str) -> AiError {
    AiError::Io(msg.to_string())
}

fn path_cstring(path: &str) -> Result<CString, AiError> {
    CString::new(path.as_bytes()).map_err(|_| io_err("path contains NUL byte"))
}

struct FdGuard(c_int);

impl FdGuard {
    fn close_now(mut self) -> bool {
        let fd = self.0;
        self.0 = -1;
        unsafe { close(fd) == 0 }
    }
}

impl Drop for FdGuard {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe {
                close(self.0);
            }
        }
    }
}

unsafe extern "C" fn list_entry_cb(name: *const c_char, user_data: *mut c_void) -> c_int {
    if name.is_null() || user_data.is_null() {
        return -1;
    }
    let out = &mut *(user_data as *mut Vec<String>);
    out.push(CStr::from_ptr(name).to_string_lossy().into_owned());
    0
}

pub struct EwokPlatform;

impl Platform for EwokPlatform {
    fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, AiError> {
        let c_path = path_cstring(path)?;
        let fd = unsafe { ai_shim_open_read(c_path.as_ptr()) };
        if fd < 0 {
            return Err(io_err("open file failed"));
        }
        let fd_guard = FdGuard(fd);
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            let n = unsafe {
                ai_shim_read_once(fd_guard.0, chunk.as_mut_ptr() as *mut c_void, chunk.len())
            };
            if n < 0 {
                return Err(io_err("read file failed"));
            }
            if n == 0 {
                break;
            }
            let n = n as usize;
            if out.len().saturating_add(n) > max_bytes {
                return Err(io_err("file exceeds max_bytes limit"));
            }
            out.extend_from_slice(&chunk[..n]);
        }
        Ok(out)
    }

    fn write_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        let c_path = path_cstring(path)?;
        let pid = unsafe { getpid() };
        let mut c_tmp_opt: Option<CString> = None;
        let mut fd: c_int = -1;
        for _ in 0..8 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_str = format!("{}.tmp.{}.{}", path, pid, seq);
            let c_tmp = path_cstring(&tmp_str)?;
            let opened = unsafe { ai_shim_open_excl_0600(c_tmp.as_ptr()) };
            if opened >= 0 {
                fd = opened;
                c_tmp_opt = Some(c_tmp);
                break;
            }
        }
        let c_tmp = match c_tmp_opt {
            Some(v) => v,
            None => return Err(io_err("open unique tmp file for 0600 write failed")),
        };

        let fd_guard = FdGuard(fd);
        let wok = unsafe { ai_shim_write_all(fd, data.as_ptr() as *const c_void, data.len()) } == 0;
        let cok = fd_guard.close_now();
        if !wok || !cok {
            unsafe {
                ai_shim_unlink(c_tmp.as_ptr());
            }
            return Err(io_err("write tmp file failed"));
        }
        if unsafe { ai_shim_rename(c_tmp.as_ptr(), c_path.as_ptr()) } != 0 {
            unsafe {
                ai_shim_unlink(c_tmp.as_ptr());
            }
            return Err(io_err("rename tmp file failed"));
        }
        if unsafe { ai_shim_chmod_0600(c_path.as_ptr()) } != 0 {
            return Err(io_err("chmod 0600 target failed"));
        }
        Ok(())
    }

    fn append_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        let c_path = path_cstring(path)?;
        let fd = unsafe { ai_shim_open_write_0600(c_path.as_ptr(), 1) };
        if fd < 0 {
            return Err(io_err("open file for 0600 append failed"));
        }
        let fd_guard = FdGuard(fd);
        let wok = unsafe { ai_shim_write_all(fd, data.as_ptr() as *const c_void, data.len()) } == 0;
        let cok = fd_guard.close_now();
        if wok && cok {
            Ok(())
        } else {
            Err(io_err("append write failed"))
        }
    }

    fn mkdirs_0700(&mut self, path: &str) -> Result<(), AiError> {
        let c_path = path_cstring(path)?;
        if unsafe { ai_shim_mkdir_p_0700(c_path.as_ptr(), 1) } == 0 {
            Ok(())
        } else {
            Err(io_err("mkdirs 0700 failed"))
        }
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<(), AiError> {
        let c_from = path_cstring(from)?;
        let c_to = path_cstring(to)?;
        if unsafe { ai_shim_rename(c_from.as_ptr(), c_to.as_ptr()) } == 0 {
            Ok(())
        } else {
            Err(io_err("rename failed"))
        }
    }

    fn list_dir(&self, path: &str) -> Result<Vec<String>, AiError> {
        let c_path = path_cstring(path)?;
        let mut names: Vec<String> = Vec::new();
        let rc = unsafe {
            ai_shim_list_dir(
                c_path.as_ptr(),
                list_entry_cb,
                &mut names as *mut Vec<String> as *mut c_void,
            )
        };
        if rc == 0 {
            Ok(names)
        } else {
            Err(io_err("list_dir failed"))
        }
    }

    fn file_mode(&self, path: &str) -> Result<u32, AiError> {
        let c_path = path_cstring(path)?;
        let mut mode: u32 = 0;
        if unsafe { ai_shim_stat_mode(c_path.as_ptr(), &mut mode) } == 0 {
            Ok(mode)
        } else {
            Err(io_err("stat mode failed"))
        }
    }

    fn is_symlink(&self, path: &str) -> bool {
        match path_cstring(path) {
            Ok(c_path) => unsafe { ai_shim_is_symlink(c_path.as_ptr()) != 0 },
            Err(_) => true,
        }
    }

    fn getcwd(&self) -> Result<String, AiError> {
        let mut buf = [0u8; 4096];
        if unsafe { ai_shim_getcwd(buf.as_mut_ptr() as *mut c_char, buf.len()) } == 0 {
            let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            Ok(s)
        } else {
            Err(io_err("getcwd failed"))
        }
    }

    fn getenv(&self, key: &str) -> Option<String> {
        let c_key = CString::new(key.as_bytes()).ok()?;
        let p = unsafe { getenv(c_key.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        }
    }

    fn time_ms(&self) -> u64 {
        let mut ms: u64 = 0;
        if unsafe { ai_shim_clock_realtime_ms(&mut ms) } == 0 {
            ms
        } else {
            0
        }
    }

    fn sleep_ms(&mut self, ms: u64) -> Result<(), AiError> {
        if unsafe { ai_shim_sleep_ms(ms) } == 0 {
            Ok(())
        } else {
            Err(io_err("sleep_ms failed"))
        }
    }

    fn entropy(&mut self, buf: &mut [u8]) -> Result<(), AiError> {
        if unsafe { ai_shim_getentropy(buf.as_mut_ptr() as *mut c_void, buf.len()) } == 0 {
            Ok(())
        } else {
            Err(io_err("getentropy failed"))
        }
    }

    fn is_stdin_tty(&self) -> bool {
        unsafe { isatty(0) == 1 }
    }

    fn is_stderr_tty(&self) -> bool {
        unsafe { isatty(2) == 1 }
    }

    fn set_stdin_echo(&mut self, enabled: bool) -> bool {
        unsafe { ai_shim_set_stdin_echo(if enabled { 1 } else { 0 }) == 1 }
    }

    fn klog_summary(&mut self, msg: &str) {
        let mut bytes = Vec::with_capacity(msg.len() + 1);
        for b in msg.bytes() {
            if b == b'\n' || b == b'\r' || b == 0 {
                bytes.push(b' ');
            } else {
                bytes.push(b);
            }
        }
        bytes.push(0);
        unsafe { ai_shim_klog(bytes.as_ptr() as *const c_char) };
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, AiError> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = unsafe { ai_shim_read_once(0, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if n >= 0 {
            Ok(n as usize)
        } else {
            Err(io_err("stdin read failed"))
        }
    }

    fn write_stdout(&mut self, data: &[u8]) -> Result<(), AiError> {
        if unsafe { ai_shim_write_all(1, data.as_ptr() as *const c_void, data.len()) } == 0 {
            Ok(())
        } else {
            Err(io_err("stdout write failed"))
        }
    }

    fn write_stderr(&mut self, data: &[u8]) -> Result<(), AiError> {
        if unsafe { ai_shim_write_all(2, data.as_ptr() as *const c_void, data.len()) } == 0 {
            Ok(())
        } else {
            Err(io_err("stderr write failed"))
        }
    }
}

struct ReqGuard(*mut c_void);

impl Drop for ReqGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { HttpsRequestFree(self.0) };
        }
    }
}

struct ResGuard(*mut c_void);

impl Drop for ResGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { HttpsResponseFree(self.0) };
        }
    }
}

struct StreamCtx<'a> {
    on_chunk: &'a mut dyn FnMut(&[u8]) -> bool,
    user_aborted: bool,
}

unsafe extern "C" fn https_stream_cb(
    data: *const c_char,
    size: c_int,
    user_data: *mut c_void,
) -> c_int {
    if user_data.is_null() {
        return -1;
    }
    if size <= 0 {
        return 0;
    }
    if data.is_null() {
        return -1;
    }
    let ctx: &mut StreamCtx<'_> = &mut *(user_data as *mut StreamCtx<'_>);
    let bytes = slice::from_raw_parts(data as *const u8, size as usize);
    if (ctx.on_chunk)(bytes) {
        0
    } else {
        ctx.user_aborted = true;
        -1
    }
}

fn build_http_err(
    prefix: &str,
    status: c_int,
    error_code: c_int,
    msg_ptr: *const c_char,
    token: Option<&str>,
) -> AiError {
    let mut msg = format!("{}: status={} error_code={}", prefix, status, error_code);
    if !msg_ptr.is_null() {
        let raw = unsafe { CStr::from_ptr(msg_ptr) }.to_string_lossy();
        let clean: String = raw
            .chars()
            .filter(|c| !c.is_control() || *c == ' ')
            .take(200)
            .collect();
        if !clean.is_empty() {
            let clean = match token {
                Some(t) if !t.is_empty() => redact_secret(&clean, t),
                _ => clean,
            };
            msg.push_str(" msg=");
            msg.push_str(&clean);
        }
    }
    AiError::Http(msg)
}

pub struct EwokHttpClient;

impl HttpClient for EwokHttpClient {
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError> {
        let token: Option<String> = req
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .and_then(|(_, v)| {
                let v = v.trim();
                let t = v
                    .strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
                    .unwrap_or(v)
                    .trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            });
        let token_ref = token.as_deref();

        let url_c = CString::new(req.url.as_bytes())
            .map_err(|_| AiError::Http("request url contains NUL".to_string()))?;
        let req_ptr = unsafe { NewHttpsRequest(url_c.as_ptr()) };
        if req_ptr.is_null() {
            return Err(AiError::Http("NewHttpsRequest returned NULL".to_string()));
        }
        let _req_guard = ReqGuard(req_ptr);

        unsafe {
            HttpsRequestSetMethod(req_ptr, b"POST\0".as_ptr() as *const c_char);
        }
        for (k, v) in &req.headers {
            let kc = CString::new(k.as_bytes())
                .map_err(|_| AiError::Http("header name contains NUL".to_string()))?;
            let vc = CString::new(v.as_bytes())
                .map_err(|_| AiError::Http("header value contains NUL".to_string()))?;
            unsafe {
                HttpsRequestAddHeader(req_ptr, kc.as_ptr(), vc.as_ptr());
            }
        }

        let timeout_ms: c_int = if req.timeout_ms > c_int::MAX as u64 {
            c_int::MAX
        } else if req.timeout_ms == 0 {
            1
        } else {
            req.timeout_ms as c_int
        };
        unsafe {
            HttpsRequestSetTimeout(req_ptr, timeout_ms);
            // Security: never forward Authorization/body to redirect targets.
            HttpsRequestSetMaxRedirections(req_ptr, 0);
            // Note: HttpsRequestSetInsecure is intentionally never referenced.
        }

        let body_c = CString::new(req.body.as_slice())
            .map_err(|_| AiError::Http("request body contains NUL byte".to_string()))?;
        unsafe {
            // tinyhttpsc HttpsRequestSendBodyStr uses BEARSSL_DEFAULT_STRATEGY ==
            // BEARSSL_HTTPS_COPY: content is deep-copied synchronously before return.
            HttpsRequestSendBodyStr(req_ptr, body_c.as_ptr() as *mut c_char);
        }
        drop(body_c);

        let res_ptr = unsafe { HttpsRequestFetch(req_ptr) };
        if res_ptr.is_null() {
            return Err(AiError::Http(
                "HTTPS fetch returned NULL response".to_string(),
            ));
        }
        let _res_guard = ResGuard(res_ptr);

        let status = unsafe { HttpsResponseGetStatusCode(res_ptr) };
        let error_code = unsafe { HttpsResponseGetErrorCode(res_ptr) };
        let has_error = unsafe { HttpsResponseError(res_ptr) };

        if error_code != 0 || has_error {
            let msg_ptr = unsafe { HttpsResponseGetErrorMsg(res_ptr) };
            return Err(build_http_err(
                "HTTPS transport/TLS error",
                status,
                error_code,
                msg_ptr,
                token_ref,
            ));
        }
        if !(200..300).contains(&status) {
            return Err(AiError::Http(format!(
                "unexpected HTTP status {} (error_code={})",
                status, error_code
            )));
        }

        let mut ctx = StreamCtx {
            on_chunk,
            user_aborted: false,
        };
        let stream_ret = unsafe {
            ai_shim_https_read_body_stream(
                HttpsResponseReadBodyStream,
                res_ptr,
                https_stream_cb,
                &mut ctx as *mut StreamCtx<'_> as *mut c_void,
            )
        };

        if stream_ret == 0 || ctx.user_aborted {
            Ok(HttpResponse {
                status: status as u16,
                error_code,
            })
        } else {
            let ec = unsafe { HttpsResponseGetErrorCode(res_ptr) };
            let msg_ptr = unsafe { HttpsResponseGetErrorMsg(res_ptr) };
            Err(build_http_err(
                "HTTPS body stream read failed",
                status,
                ec,
                msg_ptr,
                token_ref,
            ))
        }
        // req_guard and res_guard drop here on every path, freeing request and response.
    }
}

#[no_mangle]
pub extern "C" fn main(argc: i32, argv: *mut *mut c_char) -> i32 {
    let mut args: Vec<String> = Vec::new();
    if argc > 0 && !argv.is_null() {
        let n = argc as usize;
        for i in 0..n {
            unsafe {
                let p = *argv.add(i);
                if p.is_null() {
                    args.push(String::new());
                } else {
                    args.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                }
            }
        }
    }
    let mut p = EwokPlatform;
    let mut h = EwokHttpClient;
    ai_core::cli::ai_cli_run(args, &mut p, &mut h)
}
