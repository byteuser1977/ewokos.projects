use crate::image::ImageData;
use osjs_core::{Color, Rect};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DrawOp {
    Clear(Color),
    Rect(Rect, Color),
    RoundedRect(Rect, u32, Color),
    StrokeRoundedRect(Rect, u32, u32, Color),
    Circle(i32, i32, u32, Color),
    Shadow(Rect, u32, u32, i32, Color),
    ClipPush(Rect, u32),
    ClipPop,
    Text { text: String, rect: Rect, size: u32, color: Color, bold: bool, align: TextAlign },
    Image { name: String, rect: Rect },
}

pub trait Canvas {
    fn clear(&mut self, color: Color);
    fn fill_rect(&mut self, rect: Rect, color: Color);
    fn fill_rounded_rect(&mut self, rect: Rect, radius: u32, color: Color);
    fn stroke_rounded_rect(&mut self, rect: Rect, radius: u32, thickness: u32, color: Color);
    fn fill_circle(&mut self, cx: i32, cy: i32, radius: u32, color: Color);
    fn shadow(&mut self, rect: Rect, radius: u32, blur: u32, dy: i32, color: Color);
    fn push_clip(&mut self, rect: Rect, radius: u32);
    fn pop_clip(&mut self);
    fn draw_text(
        &mut self,
        text: &str,
        rect: Rect,
        size: u32,
        color: Color,
        bold: bool,
        align: TextAlign,
    );
    fn draw_image(&mut self, name: &str, image: &ImageData, rect: Rect);
}

#[derive(Default)]
pub struct RecordingCanvas {
    pub ops: Vec<DrawOp>,
}

impl RecordingCanvas {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text_ops(&self) -> Vec<&DrawOp> {
        self.ops.iter().filter(|o| matches!(o, DrawOp::Text { .. })).collect()
    }
}

impl Canvas for RecordingCanvas {
    fn clear(&mut self, color: Color) {
        self.ops.push(DrawOp::Clear(color));
    }
    fn fill_rect(&mut self, rect: Rect, color: Color) {
        self.ops.push(DrawOp::Rect(rect, color));
    }
    fn fill_rounded_rect(&mut self, rect: Rect, radius: u32, color: Color) {
        self.ops.push(DrawOp::RoundedRect(rect, radius, color));
    }
    fn stroke_rounded_rect(&mut self, rect: Rect, radius: u32, thickness: u32, color: Color) {
        self.ops.push(DrawOp::StrokeRoundedRect(rect, radius, thickness, color));
    }
    fn fill_circle(&mut self, cx: i32, cy: i32, radius: u32, color: Color) {
        self.ops.push(DrawOp::Circle(cx, cy, radius, color));
    }
    fn shadow(&mut self, rect: Rect, radius: u32, blur: u32, dy: i32, color: Color) {
        self.ops.push(DrawOp::Shadow(rect, radius, blur, dy, color));
    }
    fn push_clip(&mut self, rect: Rect, radius: u32) {
        self.ops.push(DrawOp::ClipPush(rect, radius));
    }
    fn pop_clip(&mut self) {
        self.ops.push(DrawOp::ClipPop);
    }
    fn draw_text(
        &mut self,
        text: &str,
        rect: Rect,
        size: u32,
        color: Color,
        bold: bool,
        align: TextAlign,
    ) {
        self.ops.push(DrawOp::Text {
            text: text.to_string(),
            rect,
            size,
            color,
            bold,
            align,
        });
    }
    fn draw_image(&mut self, name: &str, _image: &ImageData, rect: Rect) {
        self.ops.push(DrawOp::Image { name: name.to_string(), rect });
    }
}
