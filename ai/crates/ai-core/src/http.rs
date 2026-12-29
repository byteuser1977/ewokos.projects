//! HTTP transport abstraction (fully consistent with §4.3).

use crate::types::AiError;
use alloc::string::String;
use alloc::vec::Vec;

/// Outgoing HTTPS POST request passed to [`HttpClient::post`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    /// Absolute HTTPS URL (already validated by config/CLI).
    pub url: String,
    /// Extra request headers excluding Host/Content-Length managed by the transport.
    pub headers: Vec<(String, String)>,
    /// Request body bytes (UTF-8 JSON for the OpenAI-compatible adapters).
    pub body: Vec<u8>,
    /// Total operation timeout in milliseconds, including DNS/connect/TLS/read.
    pub timeout_ms: u64,
}

/// Minimal HTTP response metadata returned after streaming the body via `on_chunk`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Transport/TLS error code (0 on success).
    pub error_code: i32,
}

/// HTTP POST client.
///
/// Contract: `on_chunk` returning `true` continues receiving the next chunk, while returning `false` aborts the read (user aborted);
/// after a user abort it should still return `Ok(HttpResponse)` normally (the caller decides whether the partial data received is complete).
pub trait HttpClient {
    /// Execute an HTTPS POST and stream response body chunks to `on_chunk`.
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError>;
}
