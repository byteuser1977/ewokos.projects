//! Linux host `Platform` implementation (std filesystem, permissions, symlink checks, stdio).
//!
//! Enforces 0600/0700 permissions, refuses symlink components and uses atomic unique temp files.

use ai_core::platform::Platform;
use ai_core::AiError;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub struct LinuxPlatform;

impl LinuxPlatform {
    pub const fn new() -> Self {
        Self
    }
}

// Linux asm-generic value (x86_64/aarch64); used with OpenOptionsExt::custom_flags to avoid following symlinks.
const O_NOFOLLOW: i32 = 0o400000;
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn io_err(context: &str, e: io::Error) -> AiError {
    AiError::Io(format!("{}: {}", context, e))
}

/// Reject any existing component of `path` that is a symbolic link (AUD-M3/M4).
/// Stops at the first missing component: deeper components cannot exist yet.
fn reject_symlink_components(path: &str) -> io::Result<()> {
    let mut cur = PathBuf::new();
    for comp in Path::new(path).components() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "symbolic link component rejected",
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn path_has_symlink_component(path: &str) -> bool {
    let mut cur = PathBuf::new();
    for comp in Path::new(path).components() {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(_) => break,
        }
    }
    false
}

impl Platform for LinuxPlatform {
    fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, AiError> {
        reject_symlink_components(path).map_err(|e| io_err("failed to open file", e))?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(path)
            .map_err(|e| io_err("failed to open file", e))?;
        let mut buf = Vec::new();
        file.take(max_bytes.saturating_add(1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| io_err("failed to read file", e))?;
        if buf.len() > max_bytes {
            return Err(AiError::Io(format!(
                "file size exceeds max_bytes={} limit: {}",
                max_bytes, path
            )));
        }
        Ok(buf)
    }

    fn write_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        reject_symlink_components(path)
            .map_err(|e| io_err("failed to validate 0600 write target", e))?;
        let pid = std::process::id();
        let mut last_err: Option<io::Error> = None;
        for _ in 0..8 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            // Unique name in the same directory; O_CREAT|O_EXCL never follows a pre-created symlink.
            let tmp = format!("{}.tmp.{}.{}", path, pid, seq);
            let mut created = false;
            let res = (|| -> io::Result<()> {
                let mut f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .custom_flags(O_NOFOLLOW)
                    .open(&tmp)?;
                created = true;
                f.set_permissions(fs::Permissions::from_mode(0o600))?;
                f.write_all(data)?;
                f.flush()?;
                drop(f);
                fs::rename(&tmp, path)?;
                Ok(())
            })();
            match res {
                Ok(()) => return Ok(()),
                Err(e) => {
                    if created {
                        let _ = fs::remove_file(&tmp);
                    }
                    let retryable = e.kind() == io::ErrorKind::AlreadyExists;
                    last_err = Some(e);
                    if !retryable {
                        break;
                    }
                }
            }
        }
        Err(io_err(
            "failed to write 0600 file",
            last_err.unwrap_or_else(|| {
                io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "no unique temporary name available",
                )
            }),
        ))
    }

    fn append_file_0600(&mut self, path: &str, data: &[u8]) -> Result<(), AiError> {
        reject_symlink_components(path)
            .map_err(|e| io_err("failed to validate 0600 append target", e))?;
        let res = (|| -> io::Result<()> {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW)
                .open(path)?;
            f.set_permissions(fs::Permissions::from_mode(0o600))?;
            f.write_all(data)?;
            f.flush()?;
            Ok(())
        })();
        res.map_err(|e| io_err("failed to append to 0600 file", e))
    }

    fn mkdirs_0700(&mut self, path: &str) -> Result<(), AiError> {
        reject_symlink_components(path)
            .map_err(|e| io_err("failed to validate directory path", e))?;
        let target = Path::new(path);

        // Record the chain of directories that do not exist yet (up to the first existing ancestor), without touching permissions of existing regular ancestors
        let mut missing: Vec<PathBuf> = Vec::new();
        let mut cur = Some(target);
        while let Some(p) = cur {
            if p.as_os_str().is_empty() {
                break;
            }
            match fs::symlink_metadata(p) {
                Ok(_) => break,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    missing.push(p.to_path_buf());
                    cur = p.parent();
                }
                Err(e) => return Err(io_err("failed to inspect directory", e)),
            }
        }

        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(target)
            .map_err(|e| io_err("failed to create directory", e))?;

        // Directories newly created in this call (including intermediate directories) are forced to 0700, regardless of the process umask
        for dir in &missing {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .map_err(|e| io_err("failed to set directory permissions", e))?;
        }

        // Tighten the `.ai` directory to 0700 even if it already exists (and is not a symlink)
        let mut cur = Some(target);
        while let Some(p) = cur {
            if p.as_os_str().is_empty() {
                break;
            }
            if p.file_name().is_some_and(|name| name == ".ai")
                && fs::symlink_metadata(p).map(|m| m.is_dir()).unwrap_or(false)
            {
                fs::set_permissions(p, fs::Permissions::from_mode(0o700))
                    .map_err(|e| io_err("failed to set .ai directory permissions", e))?;
            }
            cur = p.parent();
        }

        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<(), AiError> {
        fs::rename(from, to).map_err(|e| io_err("failed to rename file", e))
    }

    fn list_dir(&self, path: &str) -> Result<Vec<String>, AiError> {
        reject_symlink_components(path).map_err(|e| io_err("failed to read directory", e))?;
        let rd = fs::read_dir(path).map_err(|e| io_err("failed to read directory", e))?;
        let mut names = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| io_err("failed to iterate directory entries", e))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name != "." && name != ".." {
                names.push(name);
            }
        }
        Ok(names)
    }

    fn file_mode(&self, path: &str) -> Result<u32, AiError> {
        reject_symlink_components(path).map_err(|e| io_err("failed to read file metadata", e))?;
        let meta =
            fs::symlink_metadata(path).map_err(|e| io_err("failed to read file metadata", e))?;
        if meta.file_type().is_symlink() {
            return Err(AiError::Io(format!(
                "symbolic link component rejected: {}",
                path
            )));
        }
        Ok(meta.mode() & 0o777)
    }

    fn is_symlink(&self, path: &str) -> bool {
        path_has_symlink_component(path)
    }

    fn getcwd(&self) -> Result<String, AiError> {
        let cwd = env::current_dir().map_err(|e| io_err("failed to get current directory", e))?;
        cwd.into_os_string()
            .into_string()
            .map_err(|_| AiError::Io("current working directory is not valid UTF-8".to_string()))
    }

    fn getenv(&self, key: &str) -> Option<String> {
        if key.is_empty() || key.contains('=') || key.contains('\0') {
            return None;
        }
        env::var(key).ok()
    }

    fn time_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
            .unwrap_or(0)
    }

    fn sleep_ms(&mut self, ms: u64) -> Result<(), AiError> {
        thread::sleep(Duration::from_millis(ms));
        Ok(())
    }

    fn entropy(&mut self, buf: &mut [u8]) -> Result<(), AiError> {
        let mut f =
            File::open("/dev/urandom").map_err(|e| io_err("failed to open /dev/urandom", e))?;
        f.read_exact(buf)
            .map_err(|e| io_err("failed to read /dev/urandom", e))
    }

    fn is_stdin_tty(&self) -> bool {
        use std::io::IsTerminal;
        io::stdin().is_terminal()
    }

    fn is_stderr_tty(&self) -> bool {
        use std::io::IsTerminal;
        io::stderr().is_terminal()
    }

    fn set_stdin_echo(&mut self, enabled: bool) -> bool {
        use std::io::IsTerminal;
        if !io::stdin().is_terminal() {
            return false;
        }
        let arg = if enabled { "echo" } else { "-echo" };
        std::process::Command::new("stty")
            .arg(arg)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn read_stdin(&mut self, buf: &mut [u8]) -> Result<usize, AiError> {
        let stdin = io::stdin();
        let mut lock = stdin.lock();
        loop {
            match lock.read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_err("failed to read stdin", e)),
            }
        }
    }

    fn write_stdout(&mut self, data: &[u8]) -> Result<(), AiError> {
        let stdout = io::stdout();
        let mut lock = stdout.lock();
        lock.write_all(data)
            .map_err(|e| io_err("failed to write stdout", e))?;
        lock.flush()
            .map_err(|e| io_err("failed to flush stdout", e))
    }

    fn write_stderr(&mut self, data: &[u8]) -> Result<(), AiError> {
        let stderr = io::stderr();
        let mut lock = stderr.lock();
        lock.write_all(data)
            .map_err(|e| io_err("failed to write stderr", e))?;
        lock.flush()
            .map_err(|e| io_err("failed to flush stderr", e))
    }
}
