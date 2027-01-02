//! Host-side placeholders so the workspace compiles on non-AArch64 machines.

use osjs_core::{Color, Rect, Size, Theme};
use osjs_platform::SurfaceBuffer;
use osjs_render::{Canvas, ImageStore, MockTextEngine, TextAlign, TextEngine};
use osjs_ui::{FrameRenderer, HitMap, RecordingRenderer, View};

pub struct DuiRenderer {
    inner: RecordingRenderer,
}

impl Default for DuiRenderer {
    fn default() -> Self {
        Self { inner: RecordingRenderer::default() }
    }
}

impl FrameRenderer for DuiRenderer {
    fn render(
        &mut self,
        surface: &mut dyn SurfaceBuffer,
        view: &View,
        theme: &Theme,
        text: &dyn TextEngine,
        images: &ImageStore,
    ) -> HitMap {
        self.inner.render(surface, view, theme, text, images)
    }
}

pub struct DuiTextEngine {
    inner: MockTextEngine,
}

impl Default for DuiTextEngine {
    fn default() -> Self {
        Self { inner: MockTextEngine::default() }
    }
}

impl TextEngine for DuiTextEngine {
    fn measure(&self, text: &str, size: u32, bold: bool) -> Size {
        self.inner.measure(text, size, bold)
    }

    fn draw(
        &self,
        canvas: &mut dyn Canvas,
        text: &str,
        rect: Rect,
        size: u32,
        color: Color,
        bold: bool,
        align: TextAlign,
    ) {
        self.inner.draw(canvas, text, rect, size, color, bold, align);
    }
}
