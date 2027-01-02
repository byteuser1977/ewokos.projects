use osjs_core::Rect;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UiEvent {
    PointerDown { x: i32, y: i32, button: u8, clicks: u8 },
    PointerUp { x: i32, y: i32, button: u8 },
    PointerMove { x: i32, y: i32 },
    Scroll { x: i32, y: i32, delta: i32 },
    Key { key: String, ctrl: bool },
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HitRegion {
    pub id: String,
    pub rect: Rect,
}

#[derive(Clone, Debug, Default)]
pub struct HitMap {
    pub regions: Vec<HitRegion>,
}

impl HitMap {
    pub fn add(&mut self, id: impl Into<String>, rect: Rect) {
        self.regions.push(HitRegion { id: id.into(), rect });
    }

    /// Topmost hit region (last registered wins).
    pub fn hit(&self, x: i32, y: i32) -> Option<&str> {
        self.regions
            .iter()
            .rev()
            .find(|r| r.rect.contains(x, y))
            .map(|r| r.id.as_str())
    }

    pub fn region(&self, id: &str) -> Option<Rect> {
        self.regions.iter().find(|r| r.id == id).map(|r| r.rect)
    }

    pub fn hit_prefix(&self, x: i32, y: i32, prefix: &str) -> Option<&str> {
        self.regions
            .iter()
            .rev()
            .find(|r| r.rect.contains(x, y) && r.id.starts_with(prefix))
            .map(|r| r.id.as_str())
    }
}
