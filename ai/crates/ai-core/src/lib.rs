//! `ai-core`: shared AI Shell core for EwokOS / Linux (`no_std` + `alloc`, zero external crate dependencies).
//!
//! - Platform capabilities are injected via [`platform::Platform`] (files/permissions/environment variables and the standard streams `read_stdin`,
//!   `write_stdout`, optional `write_stderr`); the platform layer implements them with `read(0, ...)` / `write(1, ...)` / `write(2, ...)`,
//!   and tests implement them with in-memory buffers.
//! - Network capabilities are injected via [`http::HttpClient`].
//! - CLI entry point: [`cli::ai_cli_run`], exit codes: `0` success, `2` argument/session/config/key error, `3` network/TLS/timeout/API error.
//! - This crate does not define `#[panic_handler]` (provided by the final platform binary crate), nor does it execute any system commands.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

#[cfg(test)]
extern crate std;

pub mod agent;
pub mod cli;
pub mod config;
pub mod context;
pub mod http;
pub mod json;
pub mod llm;
pub mod pathutil;
pub mod platform;
pub mod plugin;
pub mod progress;
pub mod prompt;
pub mod session;
pub mod tools;
pub mod types;

pub use cli::ai_cli_run;
pub use http::{HttpClient, HttpRequest, HttpResponse};
pub use platform::Platform;
pub use types::AiError;

pub const AI_CORE_VERSION: &str = "0.1.0-m1";

#[cfg(test)]
mod testutil;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_contract;
