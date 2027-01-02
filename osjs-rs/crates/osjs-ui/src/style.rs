use osjs_core::{Color, Insets};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Start,
    Center,
    End,
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Justify {
    Start,
    Center,
    End,
    SpaceBetween,
}

#[derive(Clone, Debug)]
pub struct Style {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub grow: bool,
    pub padding: Insets,
    pub gap: u32,
    pub bg: Option<Color>,
    pub radius: u32,
    pub border: Option<Color>,
    pub border_width: u32,
    pub align: Align,
    pub justify: Justify,
    pub left: Option<i32>,
    pub top: Option<i32>,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            grow: false,
            padding: Insets::default(),
            gap: 0,
            bg: None,
            radius: 0,
            border: None,
            border_width: 0,
            align: Align::Stretch,
            justify: Justify::Start,
            left: None,
            top: None,
        }
    }
}

impl Style {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn pad(mut self, v: u32) -> Self {
        self.padding = Insets::all(v);
        self
    }
    pub fn pad_xy(mut self, x: u32, y: u32) -> Self {
        self.padding = Insets::xy(x, y);
        self
    }
    pub fn gap(mut self, v: u32) -> Self {
        self.gap = v;
        self
    }
    pub fn size(mut self, w: u32, h: u32) -> Self {
        self.width = Some(w);
        self.height = Some(h);
        self
    }
    pub fn width(mut self, w: u32) -> Self {
        self.width = Some(w);
        self
    }
    pub fn height(mut self, h: u32) -> Self {
        self.height = Some(h);
        self
    }
    pub fn grow(mut self) -> Self {
        self.grow = true;
        self
    }
    pub fn bg(mut self, color: Color) -> Self {
        self.bg = Some(color);
        self
    }
    pub fn radius(mut self, r: u32) -> Self {
        self.radius = r;
        self
    }
    pub fn border(mut self, color: Color, width: u32) -> Self {
        self.border = Some(color);
        self.border_width = width;
        self
    }
    pub fn align(mut self, a: Align) -> Self {
        self.align = a;
        self
    }
    pub fn justify(mut self, j: Justify) -> Self {
        self.justify = j;
        self
    }
    pub fn pos(mut self, x: i32, y: i32) -> Self {
        self.left = Some(x);
        self.top = Some(y);
        self
    }
}
