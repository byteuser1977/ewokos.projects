//! HTTP transport abstraction (fully consistent with §4.3).

use crate::types::AiError;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub timeout_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub error_code: i32,
}

/// HTTP POST client.
///
/// Contract: `on_chunk` returning `true` continues receiving the next chunk, while returning `false` aborts the read (user aborted);
/// after a user abort it should still return `Ok(HttpResponse)` normally (the caller decides whether the partial data received is complete).
pub trait HttpClient {
    fn post(
        &mut self,
        req: &HttpRequest,
        on_chunk: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<HttpResponse, AiError>;
}
