//! OS.js package manifest loading and registry helpers.

use osjs_core::{EntryPoint, PackageManifest, PackageRegistry, Result, Vfs, WindowDefaults};

pub fn load_from_dirs(vfs: &dyn Vfs, dirs: &[String]) -> Result<PackageRegistry> {
    let mut registry = PackageRegistry::new();
    for dir in dirs {
        registry.scan_dir(vfs, dir)?;
    }
    Ok(registry)
}

pub fn builtin_manifest(
    id: &str,
    name: &str,
    icon: &str,
    width: u32,
    height: u32,
) -> PackageManifest {
    PackageManifest {
        id: id.into(),
        name: name.into(),
        version: "0.1.0".into(),
        description: String::new(),
        icon: icon.into(),
        category: "System".into(),
        entry: EntryPoint::Builtin { id: id.into() },
        window: WindowDefaults { width, height, resizable: true },
        permissions: Vec::new(),
    }
}

/// Fallback manifests so the desktop still has its built-in apps when rootfs
/// package JSON files are absent (e.g. early boot or host tests).
pub fn builtin_registry() -> PackageRegistry {
    let mut r = PackageRegistry::new();
    r.register(builtin_manifest("files", "Files", "/usr/share/osjs/icons/files.png", 860, 560));
    r.register(builtin_manifest("editor", "Text Editor", "/usr/share/osjs/icons/editor.png", 820, 600));
    r.register(builtin_manifest("terminal", "Terminal", "/usr/share/osjs/icons/terminal.png", 760, 480));
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use osjs_core::PackageRegistry;
    use osjs_vfs::LocalVfs;

    #[test]
    fn scan_manifests() {
        let base = std::env::temp_dir().join(format!("osjs-pkg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("usr/share/osjs/packages/files")).unwrap();
        std::fs::write(
            base.join("usr/share/osjs/packages/files/package.json"),
            r#"{"id":"files","name":"Files","version":"0.1.0","entry":{"type":"builtin","id":"files"}}"#,
        )
        .unwrap();
        let vfs = LocalVfs::new_host(&base);
        let mut reg = PackageRegistry::new();
        let n = reg.scan_dir(&vfs, "/usr/share/osjs/packages").unwrap();
        assert_eq!(n, 1);
        assert_eq!(reg.get("files").unwrap().name, "Files");
        assert!(matches!(reg.get("files").unwrap().entry, EntryPoint::Builtin { .. }));
        let _ = std::fs::remove_dir_all(&base);
    }
}
