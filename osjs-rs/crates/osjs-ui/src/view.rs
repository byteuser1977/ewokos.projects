use crate::style::Style;
use osjs_core::Color;
use osjs_render::TextAlign;

#[derive(Clone, Debug)]
pub struct ListItem {
    pub title: String,
    pub subtitle: Option<String>,
    pub icon: Option<String>,
}

impl ListItem {
    pub fn new(title: impl Into<String>) -> Self {
        Self { title: title.into(), subtitle: None, icon: None }
    }
    pub fn subtitle(mut self, s: impl Into<String>) -> Self {
        self.subtitle = Some(s.into());
        self
    }
    pub fn icon(mut self, s: impl Into<String>) -> Self {
        self.icon = Some(s.into());
        self
    }
}

#[derive(Clone, Debug)]
pub enum View {
    Empty,
    Stack { style: Style, children: Vec<View> },
    Row { style: Style, children: Vec<View> },
    Column { style: Style, children: Vec<View> },
    Text { style: Style, text: String, size: Option<u32>, color: Option<Color>, bold: bool, align: TextAlign },
    Image { style: Style, path: String },
    Button { id: String, label: String, style: Style, enabled: bool },
    TextInput { id: String, value: String, placeholder: String, style: Style, focused: bool, multiline: bool },
    List { id: String, items: Vec<ListItem>, selected: Option<usize>, style: Style, row_height: u32 },
    Scroll { id: String, child: Box<View>, style: Style, offset: i32 },
    Icon { id: String, glyph: String, label: Option<String>, image: Option<String>, selected: bool, style: Style },
    Divider { style: Style },
    Spacer { style: Style },
}

impl View {
    pub fn stack(children: Vec<View>) -> Self {
        View::Stack { style: Style::new(), children }
    }
    pub fn row(children: Vec<View>) -> Self {
        View::Row { style: Style::new().gap(6), children }
    }
    pub fn column(children: Vec<View>) -> Self {
        View::Column { style: Style::new().gap(6), children }
    }
    pub fn text(text: impl Into<String>) -> Self {
        View::Text {
            style: Style::new(),
            text: text.into(),
            size: None,
            color: None,
            bold: false,
            align: TextAlign::Left,
        }
    }
    pub fn button(id: impl Into<String>, label: impl Into<String>) -> Self {
        View::Button { id: id.into(), label: label.into(), style: Style::new(), enabled: true }
    }
    pub fn text_input(id: impl Into<String>, value: impl Into<String>, placeholder: impl Into<String>) -> Self {
        View::TextInput {
            id: id.into(),
            value: value.into(),
            placeholder: placeholder.into(),
            style: Style::new(),
            focused: false,
            multiline: false,
        }
    }
    pub fn list(id: impl Into<String>, items: Vec<ListItem>) -> Self {
        View::List { id: id.into(), items, selected: None, style: Style::new(), row_height: 30 }
    }
    pub fn scroll(id: impl Into<String>, child: View) -> Self {
        View::Scroll { id: id.into(), child: Box::new(child), style: Style::new(), offset: 0 }
    }
    pub fn icon(id: impl Into<String>, glyph: impl Into<String>, label: impl Into<String>) -> Self {
        View::Icon {
            id: id.into(),
            glyph: glyph.into(),
            label: Some(label.into()),
            image: None,
            selected: false,
            style: Style::new(),
        }
    }
    pub fn spacer() -> Self {
        View::Spacer { style: Style::new().grow() }
    }
    pub fn divider() -> Self {
        View::Divider { style: Style::new() }
    }

    pub fn with_style(self, style: Style) -> Self {
        match self {
            View::Stack { children, .. } => View::Stack { style, children },
            View::Row { children, .. } => View::Row { style, children },
            View::Column { children, .. } => View::Column { style, children },
            View::Text { text, size, color, bold, align, .. } => {
                View::Text { style, text, size, color, bold, align }
            }
            View::Image { path, .. } => View::Image { style, path },
            View::Button { id, label, enabled, .. } => View::Button { id, label, style, enabled },
            View::TextInput { id, value, placeholder, focused, multiline, .. } => {
                View::TextInput { id, value, placeholder, style, focused, multiline }
            }
            View::List { id, items, selected, row_height, .. } => {
                View::List { id, items, selected, style, row_height }
            }
            View::Scroll { id, child, offset, .. } => View::Scroll { id, child, style, offset },
            View::Icon { id, glyph, label, image, selected, .. } => {
                View::Icon { id, glyph, label, image, selected, style }
            }
            View::Divider { .. } => View::Divider { style },
            View::Spacer { .. } => View::Spacer { style },
            View::Empty => View::Empty,
        }
    }

    pub fn style(&self) -> &Style {
        match self {
            View::Empty => &EMPTY_STYLE,
            View::Stack { style, .. }
            | View::Row { style, .. }
            | View::Column { style, .. }
            | View::Text { style, .. }
            | View::Image { style, .. }
            | View::Button { style, .. }
            | View::TextInput { style, .. }
            | View::List { style, .. }
            | View::Scroll { style, .. }
            | View::Icon { style, .. }
            | View::Divider { style }
            | View::Spacer { style } => style,
        }
    }
}

static EMPTY_STYLE: Style = Style {
    width: None,
    height: None,
    grow: false,
    padding: osjs_core::Insets { left: 0, top: 0, right: 0, bottom: 0 },
    gap: 0,
    bg: None,
    radius: 0,
    border: None,
    border_width: 0,
    align: crate::style::Align::Stretch,
    justify: crate::style::Justify::Start,
    left: None,
    top: None,
};
