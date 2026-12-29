//! Platform abstraction trait (implemented by `ai-ewokos` and `ai-linux`).
//!
//! In addition to the 14 file/environment/time methods in §4.3, standard input/output abstraction methods are added so that
//! the `ai_cli_run(args, p, h)` signature stays unchanged and can run in pure in-memory tests:
//! - `read_stdin`: the platform layer implements it with `read(0, buf.as_mut_ptr(), buf.len())`, returning the number of bytes read,
//!   with `0` meaning EOF; tests implement it with an in-memory byte stream. `&mut self` makes it easy to maintain the stream position.
//! - `write_stdout`: the platform layer calls `write(1, ...)` in a loop until all bytes are written or an error occurs.
//! - `write_stderr`: defaults to forwarding to `write_stdout`; the platform layer should override it with `write(2, ...)` (tests override it to capture stderr separately).

use crate::types::AiError;
use alloc::string::String;
use alloc::vec::Vec;

pub trait Platform {
    /// Read file contents (bytes), reading at most `max_bytes` bytes; returns `Err(AiError::Io)` if the file exceeds `max_bytes` or does not exist.
    /// Must reject symbolic link components and open the final component without following links (AUD-M3/M4).
    /// Callers that need to check a 64 KiB boundary can pass `limit + 1` and compare the length themselves.
    fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, AiError>;
    /// Atomically write a file with 0600 permissions: writes a unique temporary file in the same directory
    /// (`O_CREAT|O_EXCL|O_NOFOLLOW`, unguessable/non-reused name) then `rename`s over the target file.
    /// Target and ancestor symlinks are rejected (AUD-M3).
    fn write_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError>;
    /// Append to a file with 0600 permissions (creates it with 0600 if it does not exist).
    /// Rejects symbolic link components and opens the final component without following links (AUD-M3).
    fn append_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError>;
    /// Recursively create directories (`mkdir -p` semantics; returns `Ok` if the directory already exists) with 0700 permissions.
    /// Rejects symbolic link components so an attacker-controlled `.ai`/sessions symlink cannot redirect writes (AUD-M3).
    fn mkdirs_0700(&mut self, path: &str) -> Result<(), AiError>;
    /// Rename/move a file, overwriting the target.
    fn rename(&mut self, from: &str, to: &str) -> Result<(), AiError>;
    /// List entry names in a directory (without path prefix, without `.`/`..`); returns `Err` if not a directory or missing.
    /// Rejects symlink directory paths (AUD-M4).
    fn list_dir(&self, path: &str) -> Result<Vec<String>, AiError>;
    /// Return permission bits (at least the low 9 bits `0o777`, possibly with higher bits; key validation only checks `mode & 0o077`).
    /// Uses lstat semantics and returns `Err` when the path or an ancestor is a symbolic link (AUD-M3).
    fn file_mode(&self, path: &str) -> Result<u32, AiError>;
    /// Return true when `path` itself or any existing path component is a symbolic link.
    /// Used by the read-only guardrail and sensitive-file writers to reject symlink redirection.
    fn is_symlink(&self, _path: &str) -> bool {
        false
    }
    /// Current working directory (absolute path).
    fn getcwd(&self) -> Result<String, AiError>;
    /// Read an environment variable (returns `None` if absent).
    fn getenv(&self, key: &str) -> Option<String>;
    /// Current time (epoch milliseconds).
    fn time_ms(&self) -> u64;
    /// Sleep for the specified number of milliseconds.
    fn sleep_ms(&mut self, ms: u64) -> Result<(), AiError>;
    /// Fill the buffer with random bytes from an entropy source.
    fn entropy(&mut self, buf: &mut [u8]) -> Result<(), AiError>;

    /// Read a byte stream from standard input (fd 0), returning the number of bytes read, with `0` meaning EOF.
    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, AiError>;
    /// Write to standard output (fd 1); implementations must ensure all bytes are written or return `Err`.
    fn write_stdout(&mut self, data: &[u8]) -> Result<(), AiError>;
    /// Write to standard error (fd 2); defaults to forwarding to `write_stdout`.
    fn write_stderr(&mut self, data: &[u8]) -> Result<(), AiError> {
        self.write_stdout(data)
    }
    /// Whether standard input is an interactive terminal, used to decide whether first-run model setup may prompt the user.
    fn is_stdin_tty(&self) -> bool {
        false
    }
    /// Enable or disable terminal echo on standard input (used while reading an
    /// API key in the setup wizard). Returns true when the setting was applied;
    /// implementations without a terminal fall back to returning false.
    fn set_stdin_echo(&mut self, _enabled: bool) -> bool {
        false
    }
    /// Best-effort `logd`/klog audit summary hook. Implemented on EwokOS via
    /// klog(); hosts without logd leave this as a no-op.
    fn klog_summary(&mut self, _msg: &str) {}
    /// Whether standard error is an interactive terminal; used to enable TTY-only thinking/progress UI without polluting stdout.
    fn is_stderr_tty(&self) -> bool {
        false
    }
}
