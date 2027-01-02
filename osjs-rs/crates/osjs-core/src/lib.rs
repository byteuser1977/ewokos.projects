//! Platform-independent domain model for the OS.js Rust desktop.

pub mod color;
pub mod error;
pub mod geometry;
pub mod package;
pub mod settings;
pub mod theme;
pub mod vfs;
pub mod window;

pub use color::Color;
pub use error::{OsjsError, Result};
pub use geometry::{Insets, Point, Rect, Size};
pub use package::{EntryPoint, PackageManifest, PackageRegistry, Permission, WindowDefaults};
pub use settings::Settings;
pub use theme::Theme;
pub use vfs::{FileKind, Vfs, VfsEntry};
pub use window::{WindowId, WindowInfo, WindowRole, WindowSpec, WindowState};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_intersection_and_insets() {
        let a = Rect::new(10, 10, 100, 80);
        let b = Rect::new(60, 40, 100, 80);
        assert_eq!(a.intersect(&b), Rect::new(60, 40, 50, 50));
        assert!(a.contains(10, 10));
        assert!(!a.contains(110, 10));
        let inner = a.inset(Insets::all(10));
        assert_eq!(inner, Rect::new(20, 20, 80, 60));
        assert!(Rect::new(0, 0, 10, 10).is_empty() == false);
    }

    #[test]
    fn settings_merge_and_theme() {
        let mut s = Settings::default();
        s.merge_json(r#"{"theme":"dark","panel_height":40}"#).unwrap();
        assert_eq!(s.theme, "dark");
        assert_eq!(s.panel_height, 40);
        assert_eq!(s.home, "/home/root");
        let t = Theme::dark();
        assert_eq!(t.name, "dark");
        assert!(t.text.0 != Theme::default().text.0);
    }

    #[test]
    fn color_and_manifest_parse() {
        assert_eq!(Color::parse("#3b82f6"), Some(Color::rgb(0x3b, 0x82, 0xf6)));
        assert_eq!(Color::parse("80ff0000"), Some(Color::argb(0x80, 0xff, 0, 0)));
        let m: PackageManifest = serde_json::from_str(
            r#"{"id":"files","name":"Files","entry":{"type":"builtin","id":"files"}}"#,
        )
        .unwrap();
        assert!(matches!(m.entry, EntryPoint::Builtin { .. }));
        assert_eq!(m.window.width, 800);
    }

    #[test]
    fn window_specs_have_expected_roles() {
        let d = WindowSpec::desktop("desk", Size::new(100, 100));
        assert_eq!(d.role, WindowRole::Desktop);
        assert!(!d.focusable);
        assert!(d.skip_taskbar);
        let n = WindowSpec::normal("files", "Files", Size::new(640, 480));
        assert_eq!(n.role, WindowRole::Normal);
        assert!(n.decorated && n.focusable);
    }
}
