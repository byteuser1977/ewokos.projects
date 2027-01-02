use crate::Color;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Theme {
    pub name: String,
    pub panel_bg: Color,
    pub panel_fg: Color,
    pub desktop_bg: Color,
    pub window_bg: Color,
    pub surface: Color,
    pub surface_alt: Color,
    pub border: Color,
    pub text: Color,
    pub text_muted: Color,
    pub accent: Color,
    pub button_bg: Color,
    pub button_hover: Color,
    pub button_active: Color,
    pub selection: Color,
    pub danger: Color,
    pub radius: u32,
    pub panel_height: u32,
    pub font_size: u32,
    pub title_size: u32,
    pub small_size: u32,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            name: "standard".into(),
            panel_bg: Color::rgb(38, 44, 56),
            panel_fg: Color::rgb(240, 244, 250),
            desktop_bg: Color::rgb(24, 34, 52),
            window_bg: Color::rgb(248, 249, 251),
            surface: Color::rgb(255, 255, 255),
            surface_alt: Color::rgb(238, 241, 246),
            border: Color::rgb(206, 212, 222),
            text: Color::rgb(28, 34, 44),
            text_muted: Color::rgb(104, 114, 130),
            accent: Color::rgb(59, 130, 246),
            button_bg: Color::rgb(233, 238, 246),
            button_hover: Color::rgb(219, 229, 244),
            button_active: Color::rgb(203, 219, 242),
            selection: Color::rgb(219, 234, 254),
            danger: Color::rgb(220, 38, 38),
            radius: 8,
            panel_height: 36,
            font_size: 16,
            title_size: 20,
            small_size: 13,
        }
    }
}

impl Theme {
    pub fn from_json(text: &str) -> crate::Result<Self> {
        let mut theme: Theme = serde_json::from_str(text)?;
        if theme.name.is_empty() {
            theme.name = "standard".into();
        }
        Ok(theme)
    }

    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| Theme::from_json(&s).ok())
            .unwrap_or_default()
    }

    pub fn dark() -> Self {
        Self {
            name: "dark".into(),
            panel_bg: Color::rgb(22, 25, 32),
            panel_fg: Color::rgb(235, 238, 244),
            desktop_bg: Color::rgb(12, 16, 24),
            window_bg: Color::rgb(30, 34, 42),
            surface: Color::rgb(38, 43, 53),
            surface_alt: Color::rgb(48, 54, 66),
            border: Color::rgb(68, 76, 92),
            text: Color::rgb(236, 240, 247),
            text_muted: Color::rgb(158, 168, 184),
            accent: Color::rgb(96, 165, 250),
            button_bg: Color::rgb(54, 61, 74),
            button_hover: Color::rgb(66, 75, 92),
            button_active: Color::rgb(78, 90, 110),
            selection: Color::rgb(30, 64, 120),
            danger: Color::rgb(248, 113, 113),
            ..Self::default()
        }
    }

    pub fn by_name(name: &str) -> Self {
        match name {
            "dark" => Self::dark(),
            _ => Self::default(),
        }
    }
}
