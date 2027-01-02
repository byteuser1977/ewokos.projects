use crate::{render_view, HitMap, View};
use osjs_core::{Rect, Theme};
use osjs_platform::SurfaceBuffer;
use osjs_render::{ImageStore, RecordingCanvas, TextEngine};

/// Bridges the retained view tree to a concrete drawing backend.
pub trait FrameRenderer {
    fn render(
        &mut self,
        surface: &mut dyn SurfaceBuffer,
        view: &View,
        theme: &Theme,
        text: &dyn TextEngine,
        images: &ImageStore,
    ) -> HitMap;
}

/// Host-side renderer: computes layout/hit regions and records draw ops without
/// touching the surface pixels.
pub struct RecordingRenderer {
    pub last_ops: Vec<osjs_render::DrawOp>,
}

impl Default for RecordingRenderer {
    fn default() -> Self {
        Self { last_ops: Vec::new() }
    }
}

impl FrameRenderer for RecordingRenderer {
    fn render(
        &mut self,
        surface: &mut dyn SurfaceBuffer,
        view: &View,
        theme: &Theme,
        text: &dyn TextEngine,
        images: &ImageStore,
    ) -> HitMap {
        let area = Rect::new(0, 0, surface.width(), surface.height());
        let mut canvas = RecordingCanvas::new();
        let hits = render_view(view, area, &mut canvas, theme, text, images);
        self.last_ops = canvas.ops;
        hits
    }
}
