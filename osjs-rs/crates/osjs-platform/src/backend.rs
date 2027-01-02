use osjs_core::{Rect, Result, Size, WindowId, WindowInfo, WindowSpec, WindowState};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceFlags {
    pub alpha: bool,
    pub double_buffer: bool,
}

/// A drawable pixel buffer owned by a backend surface.
pub trait SurfaceBuffer {
    fn id(&self) -> u64;
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn stride(&self) -> u32;
    fn pixels(&mut self) -> &mut [u32];
    /// Refresh any backend-owned pixel pointer after a buffer swap.
    fn sync(&mut self) {}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayInfo {
    pub width: u32,
    pub height: u32,
    pub scale: u32,
    pub refresh_hz: u32,
}

impl DisplayInfo {
    pub fn logical_size(&self) -> Size {
        let s = if self.scale == 0 { 1000 } else { self.scale as u64 };
        Size::new(
            ((self.width as u64 * 1000) / s) as u32,
            ((self.height as u64 * 1000) / s) as u32,
        )
    }

    pub fn scale_factor(&self) -> f32 {
        if self.scale == 0 { 1.0 } else { self.scale as f32 / 1000.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerButton {
    Left,
    Middle,
    Right,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub keycode: u32,
    pub modifiers: u32,
    pub repeat: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeskEvent {
    PointerEnter { win: WindowId, x: i32, y: i32 },
    PointerLeave { win: WindowId },
    PointerMotion { win: WindowId, x: i32, y: i32, dx: i32, dy: i32 },
    PointerButton { win: WindowId, x: i32, y: i32, button: PointerButton, pressed: bool, clicks: u8 },
    PointerAxis { win: WindowId, x: i32, y: i32, delta: i32 },
    KeyPress { win: WindowId, key: KeyEvent },
    KeyRelease { win: WindowId, key: KeyEvent },
    TextInput { win: WindowId, text: String },
    WinConfigure { win: WindowId, x: i32, y: i32, w: u32, h: u32 },
    WinClose { win: WindowId },
    WinFocus { win: WindowId, focused: bool },
    WinState { win: WindowId, state: WindowState },
    WinInfo,
    FrameDone { win: WindowId },
    DisplayChanged,
    ThemeChanged,
}

pub trait DeskBackend {
    fn display_info(&self) -> Result<DisplayInfo>;

    fn create_surface(
        &mut self,
        width: u32,
        height: u32,
        flags: SurfaceFlags,
    ) -> Result<Box<dyn SurfaceBuffer>>;
    fn commit(&mut self, surface: &mut dyn SurfaceBuffer, damage: &[Rect]) -> Result<()>;
    fn destroy_surface(&mut self, surface: Box<dyn SurfaceBuffer>) -> Result<()>;

    fn create_window(&mut self, surface: &dyn SurfaceBuffer, spec: &WindowSpec) -> Result<WindowId>;
    fn destroy_window(&mut self, id: WindowId) -> Result<()>;
    fn show_window(&mut self, id: WindowId, show: bool) -> Result<()>;
    fn set_window_title(&mut self, id: WindowId, title: &str) -> Result<()>;
    fn set_window_surface(&mut self, id: WindowId, surface: &dyn SurfaceBuffer) -> Result<()>;
    fn set_window_state(&mut self, id: WindowId, state: WindowState) -> Result<()>;
    fn set_window_geometry(&mut self, id: WindowId, x: i32, y: i32, w: u32, h: u32) -> Result<()>;
    fn activate_window(&mut self, id: WindowId) -> Result<()>;
    fn set_strut(&mut self, id: WindowId, top: u32) -> Result<()>;
    fn request_close(&mut self, id: WindowId) -> Result<()>;
    fn list_windows(&self) -> Result<Vec<WindowInfo>>;
    fn subscribe_windows(&mut self) -> Result<()>;
    fn set_wm_policy(&mut self, desktop: bool) -> Result<()>;
    fn set_theme(&mut self, name: &str, color_scheme: &str, accent: u32) -> Result<()>;
    fn notify(&mut self, title: &str, body: &str) -> Result<()>;
    fn pointer_grab(&mut self, id: WindowId, enable: bool) -> Result<()>;
    fn clipboard_get(&mut self) -> Result<String>;
    fn clipboard_set(&mut self, text: &str) -> Result<()>;
    fn wait_event(&mut self, timeout: Duration) -> Result<Option<DeskEvent>>;
    fn time_us(&self) -> u64;
}
