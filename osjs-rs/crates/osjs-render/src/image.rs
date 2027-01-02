use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

impl ImageData {
    pub fn solid(width: u32, height: u32, color: u32) -> Self {
        Self { width, height, pixels: vec![color; (width as usize) * (height as usize)] }
    }

    pub fn pixel(&self, x: u32, y: u32) -> Option<u32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.pixels.get((y * self.width + x) as usize).copied()
    }
}

#[derive(Default)]
pub struct ImageStore {
    images: HashMap<String, Option<ImageData>>,
}

impl ImageStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: impl Into<String>, data: ImageData) {
        self.images.insert(name.into(), Some(data));
    }

    pub fn load(&mut self, path: &str) -> Option<&ImageData> {
        if !self.images.contains_key(path) {
            let data = std::fs::read(path).ok().and_then(|bytes| Self::decode(&bytes));
            self.images.insert(path.to_string(), data);
        }
        self.images.get(path).and_then(|v| v.as_ref())
    }

    pub fn get(&self, path: &str) -> Option<&ImageData> {
        self.images.get(path).and_then(|v| v.as_ref())
    }

    pub fn decode(bytes: &[u8]) -> Option<ImageData> {
        let img = image::load_from_memory(bytes).ok()?.to_rgba8();
        let (w, h) = img.dimensions();
        let pixels = img
            .pixels()
            .map(|p| {
                ((p[3] as u32) << 24) | ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32
            })
            .collect();
        Some(ImageData { width: w, height: h, pixels })
    }
}
