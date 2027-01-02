use crate::style::Style;
use osjs_core::{Color, Rect};
use osjs_render::{Canvas, TextAlign};

pub fn draw_background(canvas: &mut dyn Canvas, rect: Rect, style: &Style) {
    if let Some(bg) = style.bg {
        if style.radius > 0 {
            canvas.fill_rounded_rect(rect, style.radius, bg);
        } else {
            canvas.fill_rect(rect, bg);
        }
    }
    if let Some(border) = style.border {
        if style.border_width > 0 {
            canvas.stroke_rounded_rect(rect, style.radius, style.border_width, border);
        }
    }
}

pub fn text_color_or(color: Option<Color>, fallback: Color) -> Color {
    color.unwrap_or(fallback)
}

pub fn draw_text_in(
    canvas: &mut dyn Canvas,
    text: &str,
    rect: Rect,
    size: u32,
    color: Color,
    bold: bool,
    align: TextAlign,
) {
    if !text.is_empty() && rect.w > 0 && rect.h > 0 {
        canvas.draw_text(text, rect, size, color, bold, align);
    }
}
