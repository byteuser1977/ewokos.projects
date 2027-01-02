//! Local filesystem VFS adapter for EwokOS and host tests.

use osjs_core::{FileKind, OsjsError, Result, Vfs, VfsEntry};
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(any(target_arch = "aarch64", feature = "target_check"))]
mod ewok_native {
    use std::ffi::c_char;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct OsjsVfsEntry {
        pub name: [u8; 128],
        pub kind: u32,
        pub mode: u32,
        pub size: i64,
    }

    impl Default for OsjsVfsEntry {
        fn default() -> Self {
            Self { name: [0; 128], kind: 0, mode: 0, size: 0 }
        }
    }

    extern "C" {
        pub fn osjs_vfs_list(path: *const c_char, out: *mut OsjsVfsEntry, cap: u32) -> i32;
        pub fn osjs_write_ready_file(path: *const c_char, data: *const u8, len: usize) -> i32;
    }
}

#[derive(Clone, Debug)]
pub struct LocalVfs {
    roots: Vec<(String, PathBuf)>,
}

impl LocalVfs {
    pub fn ewokos() -> Self {
        Self {
            roots: vec![
                ("/home/root".into(), PathBuf::from("/home/root")),
                ("/usr".into(), PathBuf::from("/usr")),
                ("/apps".into(), PathBuf::from("/apps")),
                ("/tmp".into(), PathBuf::from("/tmp")),
            ],
        }
    }

    pub fn new_host(base: impl AsRef<Path>) -> Self {
        let base = base.as_ref().to_path_buf();
        let roots = vec![
            ("/home/root".to_string(), base.join("home/root")),
            ("/usr".to_string(), base.join("usr")),
            ("/apps".to_string(), base.join("apps")),
            ("/tmp".to_string(), base.join("tmp")),
        ];
        for (_, p) in &roots {
            let _ = fs::create_dir_all(p);
        }
        Self { roots }
    }

    pub fn home(&self) -> &str {
        "/home/root"
    }

    fn resolve(&self, path: &str) -> Result<(PathBuf, String)> {
        let mut normalized = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/home/root/{}", path.trim_start_matches("./"))
        };
        // Lexical normalization; `..` is rejected to keep apps inside their roots.
        let mut parts: Vec<&str> = Vec::new();
        for part in normalized.split('/') {
            match part {
                "" | "." => {}
                ".." => return Err(OsjsError::Permission(format!("path escape: {path}"))),
                p => parts.push(p),
            }
        }
        normalized = format!("/{}", parts.join("/"));
        if normalized == "/" {
            return Err(OsjsError::Permission("root is not a VFS mount".into()));
        }
        let mut best: Option<(&str, &PathBuf)> = None;
        for (prefix, base) in &self.roots {
            if normalized == *prefix || normalized.starts_with(&format!("{prefix}/")) {
                if best.map(|(p, _)| prefix.len() > p.len()).unwrap_or(true) {
                    best = Some((prefix.as_str(), base));
                }
            }
        }
        let (prefix, base) = best.ok_or_else(|| OsjsError::Permission(format!("outside roots: {path}")))?;
        let rest = normalized[prefix.len()..].trim_start_matches('/');
        Ok((base.join(rest), normalized))
    }

    fn entry_for(&self, path: &str, meta: &fs::Metadata) -> VfsEntry {
        let name = path.rsplit('/').next().unwrap_or(path).to_string();
        let kind = if meta.is_dir() { FileKind::Directory } else if meta.is_file() { FileKind::File } else { FileKind::Other };
        VfsEntry { name, path: path.to_string(), kind, size: meta.len() }
    }
}

impl Vfs for LocalVfs {
    fn read(&self, path: &str) -> Result<Vec<u8>> {
        let (p, _) = self.resolve(path)?;
        fs::read(p).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => OsjsError::NotFound(path.into()),
            _ => OsjsError::Io(e),
        })
    }

    fn write(&mut self, path: &str, data: &[u8]) -> Result<()> {
        let (p, _norm) = self.resolve(path)?;
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        #[cfg(any(target_arch = "aarch64", feature = "target_check"))]
        {
            use std::ffi::CString;
            if let Ok(c) = CString::new(_norm) {
                let rc = unsafe { ewok_native::osjs_write_ready_file(c.as_ptr(), data.as_ptr(), data.len()) };
                if rc == 0 {
                    return Ok(());
                }
            }
        }
        let tmp = p.with_extension("osjs.tmp");
        if fs::write(&tmp, data).is_ok() && fs::rename(&tmp, &p).is_ok() {
            return Ok(());
        }
        let _ = fs::remove_file(&tmp);
        fs::write(&p, data)?;
        Ok(())
    }

    fn read_dir(&self, path: &str) -> Result<Vec<VfsEntry>> {
        let (p, norm) = self.resolve(path)?;
        #[cfg(any(target_arch = "aarch64", feature = "target_check"))]
        {
            use std::ffi::CString;
            if let Ok(c) = CString::new(norm.clone()) {
                let mut buf = [ewok_native::OsjsVfsEntry::default(); 256];
                let n = unsafe { ewok_native::osjs_vfs_list(c.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) };
                if n >= 0 {
                    let mut out = Vec::with_capacity(n as usize);
                    for entry in buf.iter().take(n as usize) {
                        let len = entry.name.iter().position(|b| *b == 0).unwrap_or(entry.name.len());
                        let name = String::from_utf8_lossy(&entry.name[..len]).to_string();
                        let child_path = if norm == "/" { format!("/{name}") } else { format!("{norm}/{name}") };
                        let kind = match entry.kind {
                            1 => FileKind::Directory,
                            2 => FileKind::File,
                            _ => FileKind::Other,
                        };
                        out.push(VfsEntry { name, path: child_path, kind, size: entry.size.max(0) as u64 });
                    }
                    out.sort_by(|a, b| b.is_dir().cmp(&a.is_dir()).then(a.name.cmp(&b.name)));
                    return Ok(out);
                }
                if n == -1 {
                    return Err(OsjsError::NotFound(path.into()));
                }
            }
        }
        let rd = fs::read_dir(p).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => OsjsError::NotFound(path.into()),
            _ => OsjsError::Io(e),
        })?;
        let mut out = Vec::new();
        for item in rd {
            let item = item?;
            let name = item.file_name().to_string_lossy().to_string();
            let child_path = if norm == "/" { format!("/{name}") } else { format!("{norm}/{name}") };
            let meta = item.metadata()?;
            out.push(self.entry_for(&child_path, &meta));
        }
        out.sort_by(|a, b| b.is_dir().cmp(&a.is_dir()).then(a.name.cmp(&b.name)));
        Ok(out)
    }

    fn stat(&self, path: &str) -> Result<VfsEntry> {
        let (p, norm) = self.resolve(path)?;
        let meta = fs::metadata(p).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => OsjsError::NotFound(path.into()),
            _ => OsjsError::Io(e),
        })?;
        Ok(self.entry_for(&norm, &meta))
    }

    fn mkdir(&mut self, path: &str) -> Result<()> {
        let (p, _) = self.resolve(path)?;
        fs::create_dir_all(p)?;
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<()> {
        let (p, _) = self.resolve(path)?;
        let meta = fs::metadata(&p).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => OsjsError::NotFound(path.into()),
            _ => OsjsError::Io(e),
        })?;
        if meta.is_dir() {
            fs::remove_dir_all(p)?;
        } else {
            fs::remove_file(p)?;
        }
        Ok(())
    }

    fn rename(&mut self, from: &str, to: &str) -> Result<()> {
        let (a, _) = self.resolve(from)?;
        let (b, _) = self.resolve(to)?;
        fs::rename(a, b)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_base(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("osjs-vfs-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn read_write_list_and_reject_escape() {
        let base = temp_base("rw");
        let mut vfs = LocalVfs::new_host(&base);
        vfs.mkdir("/home/root/docs").unwrap();
        vfs.write("/home/root/docs/hello.txt", b"hello").unwrap();
        assert_eq!(vfs.read("/home/root/docs/hello.txt").unwrap(), b"hello");
        let entries = vfs.read_dir("/home/root/docs").unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "hello.txt");
        assert_eq!(vfs.stat("/home/root/docs").unwrap().kind, FileKind::Directory);
        assert!(vfs.read("/home/root/../etc/passwd").is_err());
        assert!(vfs.read("/etc/passwd").is_err());
        vfs.rename("/home/root/docs/hello.txt", "/home/root/docs/world.txt").unwrap();
        assert!(vfs.exists("/home/root/docs/world.txt"));
        vfs.remove("/home/root/docs/world.txt").unwrap();
        assert!(!vfs.exists("/home/root/docs/world.txt"));
        let _ = fs::remove_dir_all(&base);
    }
}
