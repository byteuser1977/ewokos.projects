use crate::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: String,
    pub desk_theme: String,
    pub color_scheme: String,
    pub accent: String,
    pub wallpaper: String,
    pub home: String,
    pub packages_dir: String,
    pub apps_dirs: Vec<String>,
    pub panel_position: String,
    pub panel_height: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: "standard".into(),
            desk_theme: "macos".into(),
            color_scheme: "light".into(),
            accent: "#3b82f6".into(),
            wallpaper: "/usr/system/wallpapers/starwars.jpg".into(),
            home: "/home/root".into(),
            packages_dir: "/usr/share/osjs/packages".into(),
            apps_dirs: vec!["/usr/share/osjs/packages".into()],
            panel_position: "top".into(),
            panel_height: 36,
        }
    }
}

impl Settings {
    pub fn from_json(text: &str) -> Result<Self> {
        Ok(serde_json::from_str(text)?)
    }

    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| Settings::from_json(&s).ok())
            .unwrap_or_default()
    }

    pub fn merge_json(&mut self, text: &str) -> Result<()> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        let mut base = serde_json::to_value(&*self)?;
        if let (Some(base_obj), Some(over_obj)) = (base.as_object_mut(), value.as_object()) {
            for (k, v) in over_obj {
                base_obj.insert(k.clone(), v.clone());
            }
        }
        *self = serde_json::from_value(base)?;
        Ok(())
    }
}
