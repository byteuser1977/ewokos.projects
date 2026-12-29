//! Linux host `HttpClient` implementation backed by `ureq` (synchronous TLS POST).
//!
//! Maps timeout/TLS/HTTP failures into `AiError::Http` without leaking request secrets.

use ai_core::http::{HttpClient, HttpRequest, HttpResponse};
use ai_core::AiError;
use std::io::{self, Read};
use std::time::Duration;

pub struct LinuxHttpClient;

impl LinuxHttpClient {
    pub const fn new() -> Self {
        Self
    }
}

impl HttpClient for LinuxHttpClient {
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError> {
        let timeout = Duration::from_millis(req.timeout_ms);
        // In ureq 2.12 the method is redirects(0) (not max_redirects); with 0, 3xx returns the response directly without following redirects;
        // timeout is the total timeout including response body reading; timeout_connect is set separately to prevent the default 30s connect timeout from overriding a short timeout_ms.
        let agent = ureq::AgentBuilder::new()
            .timeout(timeout)
            .timeout_connect(timeout)
            .redirects(0)
            .build();

        let mut request = agent.post(&req.url);
        for (k, v) in &req.headers {
            request = request.set(k, v);
        }

        let resp = match request.send_bytes(&req.body) {
            Ok(r) => r,
            Err(ureq::Error::Status(code, _)) => {
                return Err(AiError::Http(format!("HTTP status code error: {}", code)));
            }
            Err(ureq::Error::Transport(t)) => {
                return Err(AiError::Http(format!(
                    "HTTP transport error ({})",
                    t.kind()
                )));
            }
        };

        let status = resp.status();
        if !(200..300).contains(&status) {
            return Err(AiError::Http(format!(
                "HTTP non-2xx status code: {}",
                status
            )));
        }

        let mut reader = resp.into_reader();
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if !on_chunk(&buf[..n]) {
                        return Ok(HttpResponse {
                            status,
                            error_code: 0,
                        });
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(AiError::Http(format!(
                        "failed to read HTTP response body ({:?})",
                        e.kind()
                    )));
                }
            }
        }

        Ok(HttpResponse {
            status,
            error_code: 0,
        })
    }
}
