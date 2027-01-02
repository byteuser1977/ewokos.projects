use crate::input::{HitMap, UiEvent};
use crate::paint::{draw_background, draw_text_in};
use crate::style::{Align, Justify};
use crate::view::View;
use osjs_core::{Insets, Rect, Size, Theme};
use osjs_render::{Canvas, ImageStore, TextAlign, TextEngine};

#[allow(dead_code)]
fn _event_used(_: &UiEvent) {}

pub fn render_view(
    view: &View,
    area: Rect,
    canvas: &mut dyn Canvas,
    theme: &Theme,
    text: &dyn TextEngine,
    images: &ImageStore,
) -> HitMap {
    let mut hits = HitMap::default();
    render_node(view, area, canvas, theme, text, images, &mut hits);
    hits
}

fn intrinsic(view: &View, text: &dyn TextEngine, theme: &Theme) -> Size {
    let style = view.style();
    let base = match view {
        View::Empty => Size::new(0, 0),
        View::Stack { children, .. } => {
            let mut w = 0;
            let mut h = 0;
            for c in children {
                let s = intrinsic(c, text, theme);
                w = w.max(s.width);
                h = h.max(s.height);
            }
            Size::new(w, h)
        }
        View::Row { children, .. } => {
            let mut w = 0;
            let mut h = 0;
            for c in children {
                let s = intrinsic(c, text, theme);
                w += s.width;
                h = h.max(s.height);
            }
            Size::new(w + style.gap * children.len().saturating_sub(1) as u32, h)
        }
        View::Column { children, .. } => {
            let mut w = 0;
            let mut h = 0;
            for c in children {
                let s = intrinsic(c, text, theme);
                w = w.max(s.width);
                h += s.height;
            }
            Size::new(w, h + style.gap * children.len().saturating_sub(1) as u32)
        }
        View::Text { text: value, size, bold, .. } => {
            let sz = size.unwrap_or(theme.font_size);
            let s = text.measure(value, sz, *bold);
            Size::new(s.width.max(8), s.height.max(sz))
        }
        View::Image { .. } => Size::new(0, 0),
        View::Button { label, .. } => {
            let s = text.measure(label, theme.font_size, false);
            Size::new(s.width + 24, 30)
        }
        View::TextInput { multiline, .. } => {
            if *multiline {
                Size::new(200, 120)
            } else {
                Size::new(200, 30)
            }
        }
        View::List { items, row_height, .. } => {
            Size::new(240, (items.len() as u32).max(1) * *row_height)
        }
        View::Scroll { child, .. } => intrinsic(child, text, theme),
        View::Icon { .. } => Size::new(96, 96),
        View::Divider { .. } => Size::new(1, 1),
        View::Spacer { .. } => Size::new(0, 0),
    };
    Size::new(
        style.width.unwrap_or(base.width + style.padding.horizontal()),
        style.height.unwrap_or(base.height + style.padding.vertical()),
    )
}

fn content_rect(area: Rect, style: &crate::style::Style) -> Rect {
    area.inset(style.padding)
}

fn layout_linear(
    horizontal: bool,
    area: Rect,
    style: &crate::style::Style,
    children: &[View],
    text: &dyn TextEngine,
    theme: &Theme,
) -> Vec<Rect> {
    let content = content_rect(area, style);
    if children.is_empty() {
        return Vec::new();
    }
    let gap_total = style.gap * children.len().saturating_sub(1) as u32;
    let sizes: Vec<Size> = children.iter().map(|c| intrinsic(c, text, theme)).collect();
    let grow_count = children.iter().filter(|c| c.style().grow).count() as u32;
    let total_main = if horizontal { content.w } else { content.h };
    let fixed: u32 = children
        .iter()
        .zip(&sizes)
        .filter(|(c, _)| !c.style().grow)
        .map(|(c, s)| {
            let st = c.style();
            if horizontal {
                st.width.unwrap_or(s.width)
            } else {
                st.height.unwrap_or(s.height)
            }
        })
        .sum();
    let available = total_main.saturating_sub(gap_total + fixed);
    let grow_each = if grow_count > 0 { available / grow_count } else { 0 };

    let mut rects = Vec::with_capacity(children.len());
    let mut pos = if horizontal { content.x } else { content.y };
    for (i, child) in children.iter().enumerate() {
        let st = child.style();
        let s = sizes[i];
        let main = if st.grow {
            grow_each
        } else if horizontal {
            st.width.unwrap_or(s.width)
        } else {
            st.height.unwrap_or(s.height)
        };
        let cross_avail = if horizontal { content.h } else { content.w };
        let cross_size = if horizontal { st.height.unwrap_or(s.height) } else { st.width.unwrap_or(s.width) };
        let cross = match style.align {
            Align::Stretch => {
                if horizontal {
                    st.height.unwrap_or(cross_avail)
                } else {
                    st.width.unwrap_or(cross_avail)
                }
            }
            _ => cross_size,
        };
        let cross_pos = match style.align {
            Align::Center => {
                if horizontal {
                    content.y + (cross_avail as i32 - cross as i32) / 2
                } else {
                    content.x + (cross_avail as i32 - cross as i32) / 2
                }
            }
            Align::End => {
                if horizontal {
                    content.bottom() - cross as i32
                } else {
                    content.right() - cross as i32
                }
            }
            _ => {
                if horizontal {
                    content.y
                } else {
                    content.x
                }
            }
        };
        let r = if horizontal {
            Rect::new(pos, cross_pos, main, cross)
        } else {
            Rect::new(cross_pos, pos, cross, main)
        };
        rects.push(r);
        pos += main as i32 + style.gap as i32;
    }

    // justify only affects the non-grow free space; grow already consumed it.
    if grow_count == 0 {
        let used: u32 = rects
            .iter()
            .map(|r| if horizontal { r.w } else { r.h })
            .sum::<u32>()
            + gap_total;
        let free = total_main.saturating_sub(used);
        let (shift, extra) = match style.justify {
            Justify::Start => (0, 0),
            Justify::Center => (free / 2, 0),
            Justify::End => (free, 0),
            Justify::SpaceBetween => {
                if rects.len() > 1 {
                    (0, free / (rects.len() as u32 - 1))
                } else {
                    (0, 0)
                }
            }
        };
        if shift > 0 || extra > 0 {
            for (i, r) in rects.iter_mut().enumerate() {
                let add = shift + extra * i as u32;
                if horizontal {
                    r.x += add as i32;
                } else {
                    r.y += add as i32;
                }
            }
        }
    }
    rects
}

fn render_node(
    view: &View,
    area: Rect,
    canvas: &mut dyn Canvas,
    theme: &Theme,
    text: &dyn TextEngine,
    images: &ImageStore,
    hits: &mut HitMap,
) {
    let style = view.style();
    draw_background(canvas, area, style);
    match view {
        View::Empty | View::Spacer { .. } => {}
        View::Stack { style, children } => {
            let content = content_rect(area, style);
            for child in children {
                let st = child.style();
                let r = if st.left.is_some() || st.top.is_some() {
                    let sz = intrinsic(child, text, theme);
                    Rect::new(
                        content.x + st.left.unwrap_or(0),
                        content.y + st.top.unwrap_or(0),
                        st.width.unwrap_or(sz.width),
                        st.height.unwrap_or(sz.height),
                    )
                } else {
                    content
                };
                render_node(child, r, canvas, theme, text, images, hits);
            }
        }
        View::Row { style, children } => {
            let rects = layout_linear(true, area, style, children, text, theme);
            for (child, r) in children.iter().zip(rects) {
                render_node(child, r, canvas, theme, text, images, hits);
            }
        }
        View::Column { style, children } => {
            let rects = layout_linear(false, area, style, children, text, theme);
            for (child, r) in children.iter().zip(rects) {
                render_node(child, r, canvas, theme, text, images, hits);
            }
        }
        View::Text { style, text: value, size, color, bold, align } => {
            let content = content_rect(area, style);
            let sz = size.unwrap_or(theme.font_size);
            draw_text_in(
                canvas,
                value,
                content,
                sz,
                color.unwrap_or(theme.text),
                *bold,
                *align,
            );
        }
        View::Image { style, path } => {
            let content = content_rect(area, style);
            if let Some(img) = images.get(path) {
                canvas.draw_image(path, img, content);
            } else {
                canvas.fill_rect(content, theme.desktop_bg);
            }
        }
        View::Button { id, label, style, enabled } => {
            let content = content_rect(area, style);
            let bg = if *enabled { theme.button_bg } else { theme.surface_alt };
            let fg = if *enabled { theme.text } else { theme.text_muted };
            canvas.fill_rounded_rect(content, theme.radius.min(6), bg);
            canvas.stroke_rounded_rect(content, theme.radius.min(6), 1, theme.border);
            text.draw(canvas, label, content, theme.font_size, fg, false, TextAlign::Center);
            hits.add(id.clone(), area);
        }
        View::TextInput { id, value, placeholder, style, focused, multiline } => {
            let content = content_rect(area, style);
            canvas.fill_rounded_rect(content, 6, theme.surface);
            let border = if *focused { theme.accent } else { theme.border };
            canvas.stroke_rounded_rect(content, 6, if *focused { 2 } else { 1 }, border);
            let inner = content.inset(Insets::xy(8, 5));
            let (shown, color) = if value.is_empty() {
                (placeholder.as_str(), theme.text_muted)
            } else {
                (value.as_str(), theme.text)
            };
            if *multiline {
                let mut y = inner.y;
                for line in shown.split('\n') {
                    let r = Rect::new(inner.x, y, inner.w, theme.font_size + 4);
                    text.draw(canvas, line, r, theme.font_size, color, false, TextAlign::Left);
                    y += (theme.font_size + 4) as i32;
                    if y > inner.bottom() {
                        break;
                    }
                }
            } else {
                text.draw(canvas, shown, inner, theme.font_size, color, false, TextAlign::Left);
            }
            hits.add(id.clone(), area);
        }
        View::List { id, items, selected, style, row_height } => {
            let content = content_rect(area, style);
            canvas.push_clip(content, 0);
            for (i, item) in items.iter().enumerate() {
                let y = content.y + (i as u32 * *row_height) as i32;
                let row = Rect::new(content.x, y, content.w, *row_height);
                if *selected == Some(i) {
                    canvas.fill_rect(row, theme.selection);
                }
                let mut tx = content.x + 8;
                if let Some(icon) = &item.icon {
                    let icon_rect = Rect::new(tx, y + 5, 20, 20);
                    canvas.fill_rounded_rect(icon_rect, 4, theme.accent);
                    let ch = icon.chars().next().unwrap_or('?').to_string();
                    text.draw(canvas, &ch, icon_rect, theme.small_size, theme.panel_fg, true, TextAlign::Center);
                    tx += 28;
                }
                let title_rect = Rect::new(tx, y + 2, content.w.saturating_sub((tx - content.x) as u32 + 8), 18);
                text.draw(canvas, &item.title, title_rect, theme.font_size, theme.text, false, TextAlign::Left);
                if let Some(sub) = &item.subtitle {
                    let sub_rect = Rect::new(tx, y + 17, content.w.saturating_sub((tx - content.x) as u32 + 8), 14);
                    text.draw(canvas, sub, sub_rect, theme.small_size, theme.text_muted, false, TextAlign::Left);
                }
                hits.add(format!("{id}#{i}"), row);
            }
            canvas.pop_clip();
        }
        View::Scroll { child, style, offset, .. } => {
            let content = content_rect(area, style);
            let child_size = intrinsic(child, text, theme);
            canvas.push_clip(content, 0);
            let r = Rect::new(
                content.x,
                content.y - *offset,
                content.w.max(child_size.width),
                child_size.height.max(content.h),
            );
            render_node(child, r, canvas, theme, text, images, hits);
            canvas.pop_clip();
        }
        View::Icon { id, glyph, label, image, selected, style } => {
            let content = content_rect(area, style);
            if *selected {
                canvas.fill_rounded_rect(content, 6, theme.selection);
            }
            let icon_box = Rect::new(content.x + (content.w as i32 - 48) / 2, content.y + 8, 48, 48);
            if let Some(path) = image {
                if let Some(img) = images.get(path) {
                    canvas.draw_image(path, img, icon_box);
                } else {
                    canvas.fill_rounded_rect(icon_box, 10, theme.accent);
                    text.draw(canvas, glyph, icon_box, theme.title_size, theme.panel_fg, true, TextAlign::Center);
                }
            } else {
                canvas.fill_rounded_rect(icon_box, 10, theme.accent);
                text.draw(canvas, glyph, icon_box, theme.title_size, theme.panel_fg, true, TextAlign::Center);
            }
            if let Some(label) = label {
                let label_rect = Rect::new(content.x + 2, content.y + 60, content.w.saturating_sub(4), 28);
                text.draw(canvas, label, label_rect, theme.small_size, theme.text, false, TextAlign::Center);
            }
            hits.add(id.clone(), area);
        }
        View::Divider { style } => {
            let content = content_rect(area, style);
            canvas.fill_rect(Rect::new(content.x, content.y, content.w, 1), theme.border);
        }
    }
}
