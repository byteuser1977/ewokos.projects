//! `ai-linux` binary entry point: wires the host platform and HTTP client into `ai_core::cli`.

mod http;
mod platform;

use http::LinuxHttpClient;
use platform::LinuxPlatform;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut p = LinuxPlatform::new();
    let mut h = LinuxHttpClient::new();
    let code = ai_core::cli::ai_cli_run(args, &mut p, &mut h);
    std::process::exit(code);
}

#[cfg(test)]
mod tests;
