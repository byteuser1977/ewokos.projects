use crate::canvas::{Canvas, TextAlign};
use osjs_core::{Color, Rect, Size};

pub trait TextEngine {
    fn measure(&self, text: &str, size: u32, bold: bool) -> Size;
    fn draw(
        &self,
        canvas: &mut dyn Canvas,
        text: &str,
        rect: Rect,
        size: u32,
        color: Color,
        bold: bool,
        align: TextAlign,
    );
}

/// Deterministic host-side metrics used by layout and unit tests.
#[derive(Clone, Debug)]
pub struct MockTextEngine {
    pub char_width: u32,
    pub line_gap: u32,
}

impl Default for MockTextEngine {
    fn default() -> Self {
        Self { char_width: 8, line_gap: 4 }
    }
}

impl MockTextEngine {
    pub fn new(char_width: u32) -> Self {
        Self { char_width, line_gap: 4 }
    }

    pub fn line_height(&self, size: u32) -> u32 {
        size + self.line_gap
    }
}

impl TextEngine for MockTextEngine {
    fn measure(&self, text: &str, size: u32, _bold: bool) -> Size {
        let lines: Vec<&str> = text.split('\n').collect();
        let max_chars = lines.iter().map(|l| l.chars().count() as u32).max().unwrap_or(0);
        let width = max_chars * self.char_width.max(size / 2);
        let height = (lines.len() as u32).max(1) * self.line_height(size);
        Size::new(width, height)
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
        canvas.draw_text(text, rect, size, color, bold, align);
    }
}
