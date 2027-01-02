//! `libdui` drawing and font backend for EwokOS surfaces.

use osjs_core::{Color, Rect};
use osjs_platform::SurfaceBuffer;
use osjs_render::{Canvas, ImageData, TextAlign, TextEngine};
use osjs_ui::{render_view, FrameRenderer, HitMap, View};
use osjs_core::Theme;
use std::ffi::{c_char, c_void, CString};
use std::sync::Once;

#[repr(C)]
#[derive(Clone, Copy)]
struct Gfx {
    px: *mut u32,
    w: i32,
    h: i32,
    stride_px: i32,
}

extern "C" {
    fn dui_font_init() -> bool;
    fn dui_font_role(role: i32) -> *mut c_void;
    fn dui_font_height(font: *mut c_void, px: i32) -> i32;
    fn dui_text_width(font: *mut c_void, px: i32, text: *const c_char) -> i32;
    fn dui_text_draw_box_styled(
        g: *mut Gfx,
        font: *mut c_void,
        px: i32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        text: *const c_char,
        color: u32,
        bold: bool,
        align: i32,
        vcenter: bool,
        has_clip: bool,
        cx: i32,
        cy: i32,
        cw: i32,
        ch: i32,
    );
    fn dui_draw_rrect_fill(g: *mut Gfx, x: i32, y: i32, w: i32, h: i32, r: i32, color: u32);
    fn dui_draw_rrect_outline(g: *mut Gfx, x: i32, y: i32, w: i32, h: i32, r: i32, t: i32, color: u32);
    fn dui_draw_circle_fill(g: *mut Gfx, cx: i32, cy: i32, radius: i32, color: u32);
    fn dui_draw_shadow(g: *mut Gfx, x: i32, y: i32, w: i32, h: i32, r: i32, blur: i32, dy: i32, color: u32);
    fn dui_draw_set_clip(x: i32, y: i32, w: i32, h: i32);
    fn dui_draw_clear_clip();
    fn dui_draw_set_clip_rrect(x: i32, y: i32, w: i32, h: i32, r: i32);
    fn dui_draw_clear_clip_rrect();
}

fn font_init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe {
        dui_font_init();
    });
}

fn font_role(role: i32) -> *mut c_void {
    font_init();
    unsafe { dui_font_role(role) }
}

struct DuiCanvas {
    gfx: Gfx,
    width: i32,
    height: i32,
    stride: i32,
}

impl DuiCanvas {
    fn new(surface: &mut dyn SurfaceBuffer) -> Self {
        let width = surface.width() as i32;
        let height = surface.height() as i32;
        let stride = surface.stride() as i32;
        let px = surface.pixels().as_mut_ptr();
        Self { gfx: Gfx { px, w: width, h: height, stride_px: stride }, width, height, stride }
    }

    fn blit(&mut self, image: &ImageData, rect: Rect) {
        if rect.w == 0 || rect.h == 0 || image.width == 0 || image.height == 0 {
            return;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(self.gfx.px, (self.stride * self.height) as usize) };
        for dy in 0..rect.h as i32 {
            let y = rect.y + dy;
            if y < 0 || y >= self.height {
                continue;
            }
            let sy = ((dy as u32) * image.height / rect.h.max(1)) as usize;
            for dx in 0..rect.w as i32 {
                let x = rect.x + dx;
                if x < 0 || x >= self.width {
                    continue;
                }
                let sx = ((dx as u32) * image.width / rect.w.max(1)) as usize;
                let src = image.pixels[sy * image.width as usize + sx];
                let a = (src >> 24) as u32;
                if a == 0 {
                    continue;
                }
                let idx = y * self.stride + x;
                if a >= 255 {
                    dst[idx as usize] = src;
                } else {
                    let d = dst[idx as usize];
                    let blend = |s: u32, d: u32| ((s * a + d * (255 - a)) / 255) & 0xFF;
                    let r = blend((src >> 16) & 0xFF, (d >> 16) & 0xFF);
                    let g = blend((src >> 8) & 0xFF, (d >> 8) & 0xFF);
                    let b = blend(src & 0xFF, d & 0xFF);
                    dst[idx as usize] = 0xFF00_0000 | (r << 16) | (g << 8) | b;
                }
            }
        }
    }
}

impl Canvas for DuiCanvas {
    fn clear(&mut self, color: Color) {
        self.fill_rect(Rect::new(0, 0, self.width as u32, self.height as u32), color);
    }

    fn fill_rect(&mut self, rect: Rect, color: Color) {
        if rect.w > 0 && rect.h > 0 {
            unsafe { dui_draw_rrect_fill(&mut self.gfx, rect.x, rect.y, rect.w as i32, rect.h as i32, 0, color.0) };
        }
    }

    fn fill_rounded_rect(&mut self, rect: Rect, radius: u32, color: Color) {
        if rect.w > 0 && rect.h > 0 {
            unsafe { dui_draw_rrect_fill(&mut self.gfx, rect.x, rect.y, rect.w as i32, rect.h as i32, radius as i32, color.0) };
        }
    }

    fn stroke_rounded_rect(&mut self, rect: Rect, radius: u32, thickness: u32, color: Color) {
        if rect.w > 0 && rect.h > 0 {
            unsafe {
                dui_draw_rrect_outline(
                    &mut self.gfx,
                    rect.x,
                    rect.y,
                    rect.w as i32,
                    rect.h as i32,
                    radius as i32,
                    thickness as i32,
                    color.0,
                )
            };
        }
    }

    fn fill_circle(&mut self, cx: i32, cy: i32, radius: u32, color: Color) {
        unsafe { dui_draw_circle_fill(&mut self.gfx, cx, cy, radius as i32, color.0) };
    }

    fn shadow(&mut self, rect: Rect, radius: u32, blur: u32, dy: i32, color: Color) {
        unsafe {
            dui_draw_shadow(
                &mut self.gfx,
                rect.x,
                rect.y,
                rect.w as i32,
                rect.h as i32,
                radius as i32,
                blur as i32,
                dy,
                color.0,
            )
        };
    }

    fn push_clip(&mut self, rect: Rect, radius: u32) {
        unsafe {
            if radius > 0 {
                dui_draw_set_clip_rrect(rect.x, rect.y, rect.w as i32, rect.h as i32, radius as i32);
            } else {
                dui_draw_set_clip(rect.x, rect.y, rect.w as i32, rect.h as i32);
            }
        }
    }

    fn pop_clip(&mut self) {
        unsafe {
            dui_draw_clear_clip();
            dui_draw_clear_clip_rrect();
        }
    }

    fn draw_text(&mut self, text: &str, rect: Rect, size: u32, color: Color, bold: bool, align: TextAlign) {
        let font = font_role(1);
        if font.is_null() {
            return;
        }
        let align = match align {
            TextAlign::Left => 0,
            TextAlign::Center => 1,
            TextAlign::Right => 2,
        };
        let line_h = unsafe { dui_font_height(font, size as i32) }.max(1);
        for (i, line) in text.split('\n').enumerate() {
            let y = rect.y + i as i32 * line_h;
            if y >= rect.bottom() {
                break;
            }
            let Ok(c) = CString::new(line.replace('\0', " ")) else { continue };
            unsafe {
                dui_text_draw_box_styled(
                    &mut self.gfx,
                    font,
                    size as i32,
                    rect.x,
                    y,
                    rect.w as i32,
                    line_h,
                    c.as_ptr(),
                    color.0,
                    bold,
                    align,
                    false,
                    false,
                    0,
                    0,
                    0,
                    0,
                );
            }
        }
    }

    fn draw_image(&mut self, _name: &str, image: &ImageData, rect: Rect) {
        self.blit(image, rect);
    }
}

pub struct DuiRenderer;

impl FrameRenderer for DuiRenderer {
    fn render(
        &mut self,
        surface: &mut dyn SurfaceBuffer,
        view: &View,
        theme: &Theme,
        text: &dyn TextEngine,
        images: &osjs_render::ImageStore,
    ) -> HitMap {
        let mut canvas = DuiCanvas::new(surface);
        render_view(view, Rect::new(0, 0, surface.width(), surface.height()), &mut canvas, theme, text, images)
    }
}

pub struct DuiTextEngine;

impl TextEngine for DuiTextEngine {
    fn measure(&self, text: &str, size: u32, _bold: bool) -> osjs_core::Size {
        let font = font_role(1);
        if font.is_null() {
            return osjs_core::Size::new(0, size);
        }
        let lines: Vec<&str> = text.split('\n').collect();
        let mut max_w = 0i32;
        for line in &lines {
            let Ok(c) = CString::new(line.replace('\0', " ")) else { continue };
            let w = unsafe { dui_text_width(font, size as i32, c.as_ptr()) };
            max_w = max_w.max(w);
        }
        let lh = unsafe { dui_font_height(font, size as i32) }.max(1);
        osjs_core::Size::new(max_w.max(0) as u32, (lines.len() as i32 * lh).max(0) as u32)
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
