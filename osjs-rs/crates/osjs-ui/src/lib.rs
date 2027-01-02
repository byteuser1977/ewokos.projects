//! Retained view tree, layout, painting and hit testing for OS.js Rust apps.

pub mod input;
pub mod layout;
pub mod paint;
pub mod render;
pub mod style;
pub mod view;

pub use input::{HitMap, HitRegion, UiEvent};
pub use layout::render_view;
pub use render::{FrameRenderer, RecordingRenderer};
pub use style::{Align, Justify, Style};
pub use view::{ListItem, View};

#[cfg(test)]
mod tests {
    use super::*;
    use osjs_core::{Rect, Size, Theme};
    use osjs_render::{DrawOp, ImageStore, MockTextEngine, RecordingCanvas};

    #[test]
    fn renders_panel_and_hits_buttons() {
        let view = View::Row {
            style: Style::new().pad(4).gap(6).bg(Theme::default().panel_bg),
            children: vec![
                View::button("panel:start", "OS.js"),
                View::spacer(),
                View::button("panel:settings", "Settings"),
            ],
        };
        let theme = Theme::default();
        let text = MockTextEngine::default();
        let images = ImageStore::new();
        let mut canvas = RecordingCanvas::new();
        let hits = render_view(
            &view,
            Rect::new(0, 0, 800, 36),
            &mut canvas,
            &theme,
            &text,
            &images,
        );
        let start = hits.region("panel:start").unwrap();
        let settings = hits.region("panel:settings").unwrap();
        assert!(start.x <= 8);
        assert!(settings.right() <= 800);
        assert_eq!(hits.hit(start.x + 2, start.y + 2), Some("panel:start"));
        assert!(!canvas.ops.is_empty());
        assert!(canvas.text_ops().iter().any(|o| matches!(o, DrawOp::Text { text, .. } if text == "OS.js")));
    }

    #[test]
    fn column_layout_and_list_rows() {
        let view = View::Column {
            style: Style::new().gap(4).pad(6),
            children: vec![
                View::text("Header"),
                View::List {
                    id: "list".into(),
                    items: vec![ListItem::new("a"), ListItem::new("b")],
                    selected: Some(1),
                    style: Style::new().grow(),
                    row_height: 30,
                },
            ],
        };
        let mut canvas = RecordingCanvas::new();
        let hits = render_view(
            &view,
            Rect::new(0, 0, 300, 200),
            &mut canvas,
            &Theme::default(),
            &MockTextEngine::default(),
            &ImageStore::new(),
        );
        let r0 = hits.region("list#0").unwrap();
        let r1 = hits.region("list#1").unwrap();
        assert_eq!(r0.h, 30);
        assert_eq!(r1.y, r0.y + 30);
        assert_eq!(hits.hit(r1.x + 2, r1.y + 2), Some("list#1"));
    }

    #[test]
    fn text_input_hit_and_multiline_measure() {
        let view = View::TextInput {
            id: "editor:input".into(),
            value: "a\nb".into(),
            placeholder: "placeholder".into(),
            style: Style::new().size(200, 80),
            focused: true,
            multiline: true,
        };
        let mut canvas = RecordingCanvas::new();
        let hits = render_view(
            &view,
            Rect::new(0, 0, 200, 80),
            &mut canvas,
            &Theme::default(),
            &MockTextEngine::default(),
            &ImageStore::new(),
        );
        let r = hits.region("editor:input").unwrap();
        assert_eq!(hits.hit(r.x + 4, r.y + 4), Some("editor:input"));
        assert!(canvas.text_ops().len() >= 2);
    }

    #[test]
    fn style_size_override_and_icon() {
        let icon = View::icon("desk:files", "F", "Files").with_style(Style::new().size(92, 92).pos(10, 20));
        let view = View::Stack { style: Style::new(), children: vec![icon] };
        let mut canvas = RecordingCanvas::new();
        let hits = render_view(
            &view,
            Rect::new(0, 0, 300, 200),
            &mut canvas,
            &Theme::default(),
            &MockTextEngine::default(),
            &ImageStore::new(),
        );
        let r = hits.region("desk:files").unwrap();
        assert_eq!(r.w, 92);
        assert_eq!(r.h, 92);
        assert_eq!(hits.hit(r.x + 10, r.y + 10), Some("desk:files"));
        let _ = Size::new(1, 1);
    }
}
