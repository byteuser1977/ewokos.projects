use crate::{OsjsError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackageManifest {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub icon: String,
    #[serde(default)]
    pub category: String,
    pub entry: EntryPoint,
    #[serde(default)]
    pub window: WindowDefaults,
    #[serde(default)]
    pub permissions: Vec<Permission>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum EntryPoint {
    Builtin { id: String },
    Exec { path: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct WindowDefaults {
    pub width: u32,
    pub height: u32,
    pub resizable: bool,
}

impl Default for WindowDefaults {
    fn default() -> Self {
        Self { width: 800, height: 560, resizable: true }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Permission {
    FsRead { path: String },
    FsWrite { path: String },
    Spawn,
    Network,
}

#[derive(Clone, Debug, Default)]
pub struct PackageRegistry {
    packages: BTreeMap<String, PackageManifest>,
}

impl PackageRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, manifest: PackageManifest) {
        self.packages.insert(manifest.id.clone(), manifest);
    }

    pub fn get(&self, id: &str) -> Option<&PackageManifest> {
        self.packages.get(id)
    }

    pub fn list(&self) -> Vec<&PackageManifest> {
        self.packages.values().collect()
    }

    pub fn len(&self) -> usize {
        self.packages.len()
    }

    pub fn is_empty(&self) -> bool {
        self.packages.is_empty()
    }

    /// Scan `dir/<package>/package.json` through any VFS implementation.
    pub fn scan_dir(&mut self, vfs: &dyn crate::Vfs, dir: &str) -> Result<usize> {
        let mut added = 0;
        let entries = match vfs.read_dir(dir) {
            Ok(e) => e,
            Err(OsjsError::NotFound(_)) => return Ok(0),
            Err(e) => return Err(e),
        };
        for entry in entries {
            if !entry.is_dir() {
                continue;
            }
            let manifest_path = format!("{}/package.json", entry.path.trim_end_matches('/'));
            if let Ok(bytes) = vfs.read(&manifest_path) {
                let manifest: PackageManifest = serde_json::from_slice(&bytes)?;
                self.register(manifest);
                added += 1;
            }
        }
        Ok(added)
    }
}
