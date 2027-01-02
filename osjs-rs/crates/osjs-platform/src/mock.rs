use crate::backend::*;
use osjs_core::{Rect, Result, Size, WindowId, WindowInfo, WindowRole, WindowSpec, WindowState};
use std::collections::{HashMap, VecDeque};
use std::time::Duration;

pub struct MockSurface {
    id: u64,
    width: u32,
    height: u32,
    stride: u32,
    pixels: Vec<u32>,
}

impl SurfaceBuffer for MockSurface {
    fn id(&self) -> u64 {
        self.id
    }
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn stride(&self) -> u32 {
        self.stride
    }
    fn pixels(&mut self) -> &mut [u32] {
        &mut self.pixels
    }
}

#[derive(Clone)]
struct MockWindow {
    id: WindowId,
    spec: WindowSpec,
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    state: WindowState,
    visible: bool,
    focused: bool,
    _surface_id: u64,
}

pub struct MockBackend {
    display: DisplayInfo,
    surfaces: HashMap<u64, SurfaceFlags>,
    windows: HashMap<WindowId, MockWindow>,
    next_surface: u64,
    next_window: i32,
    events: VecDeque<DeskEvent>,
    pub calls: Vec<String>,
    pub theme: (String, String, u32),
    pub clipboard: String,
    pub notifications: Vec<(String, String)>,
    pub wm_policy_desktop: bool,
    pub time_us: u64,
    focused: Option<WindowId>,
}

impl MockBackend {
    pub fn new(display: DisplayInfo) -> Self {
        Self {
            display,
            surfaces: HashMap::new(),
            windows: HashMap::new(),
            next_surface: 1,
            next_window: 1,
            events: VecDeque::new(),
            calls: Vec::new(),
            theme: (String::new(), String::new(), 0),
            clipboard: String::new(),
            notifications: Vec::new(),
            wm_policy_desktop: false,
            time_us: 0,
            focused: None,
        }
    }

    pub fn default_display() -> Self {
        Self::new(DisplayInfo { width: 1280, height: 800, scale: 1000, refresh_hz: 60 })
    }

    pub fn push_event(&mut self, ev: DeskEvent) {
        self.events.push_back(ev);
    }

    pub fn window_info(&self, id: WindowId) -> Option<WindowInfo> {
        self.windows.get(&id).map(|w| self.info_of(w))
    }

    pub fn windows_of_role(&self, role: WindowRole) -> Vec<WindowInfo> {
        self.windows
            .values()
            .filter(|w| w.spec.role == role)
            .map(|w| self.info_of(w))
            .collect()
    }

    fn info_of(&self, w: &MockWindow) -> WindowInfo {
        WindowInfo {
            id: w.id,
            title: w.spec.title.clone(),
            app_id: w.spec.app_id.clone(),
            geometry: Rect::new(w.x, w.y, w.w, w.h),
            state: w.state,
            visible: w.visible,
        }
    }
}

impl DeskBackend for MockBackend {
    fn display_info(&self) -> Result<DisplayInfo> {
        Ok(self.display)
    }

    fn create_surface(
        &mut self,
        width: u32,
        height: u32,
        flags: SurfaceFlags,
    ) -> Result<Box<dyn SurfaceBuffer>> {
        let id = self.next_surface;
        self.next_surface += 1;
        self.surfaces.insert(id, flags);
        self.calls.push(format!("create_surface({id},{width},{height})"));
        Ok(Box::new(MockSurface {
            id,
            width,
            height,
            stride: width,
            pixels: vec![0; (width as usize) * (height as usize)],
        }))
    }

    fn commit(&mut self, surface: &mut dyn SurfaceBuffer, damage: &[Rect]) -> Result<()> {
        self.calls.push(format!("commit({},{})", surface.id(), damage.len()));
        Ok(())
    }

    fn destroy_surface(&mut self, surface: Box<dyn SurfaceBuffer>) -> Result<()> {
        self.calls.push(format!("destroy_surface({})", surface.id()));
        self.surfaces.remove(&surface.id());
        Ok(())
    }

    fn create_window(&mut self, surface: &dyn SurfaceBuffer, spec: &WindowSpec) -> Result<WindowId> {
        let id = WindowId(self.next_window);
        self.next_window += 1;
        let (x, y) = spec.position.unwrap_or((40 + id.0 * 24, 60 + id.0 * 24));
        let w = if spec.role == WindowRole::Desktop {
            self.display.width
        } else {
            spec.size.width.max(1)
        };
        let h = if spec.role == WindowRole::Desktop {
            self.display.height
        } else {
            spec.size.height.max(1)
        };
        self.windows.insert(
            id,
            MockWindow {
                id,
                spec: spec.clone(),
                x,
                y,
                w,
                h,
                state: WindowState::Normal,
                visible: true,
                focused: spec.focusable,
                _surface_id: surface.id(),
            },
        );
        self.calls.push(format!("create_window({},{:?})", id.0, spec.role));
        Ok(id)
    }

    fn destroy_window(&mut self, id: WindowId) -> Result<()> {
        self.calls.push(format!("destroy_window({})", id.0));
        self.windows.remove(&id);
        if self.focused == Some(id) {
            self.focused = None;
        }
        Ok(())
    }

    fn show_window(&mut self, id: WindowId, show: bool) -> Result<()> {
        self.calls.push(format!("show_window({id:?},{show})"));
        if let Some(w) = self.windows.get_mut(&id) {
            w.visible = show;
        }
        Ok(())
    }

    fn set_window_title(&mut self, id: WindowId, title: &str) -> Result<()> {
        self.calls.push(format!("set_title({:?},{title})", id));
        if let Some(w) = self.windows.get_mut(&id) {
            w.spec.title = title.to_string();
        }
        Ok(())
    }

    fn set_window_surface(&mut self, id: WindowId, surface: &dyn SurfaceBuffer) -> Result<()> {
        self.calls.push(format!("set_window_surface({:?},{})", id, surface.id()));
        if let Some(w) = self.windows.get_mut(&id) {
            w._surface_id = surface.id();
        }
        Ok(())
    }

    fn set_window_state(&mut self, id: WindowId, state: WindowState) -> Result<()> {
        self.calls.push(format!("set_state({:?},{state:?})", id));
        if let Some(w) = self.windows.get_mut(&id) {
            w.state = state;
            if state == WindowState::Minimized {
                w.visible = false;
            } else {
                w.visible = true;
            }
            if state == WindowState::Maximized {
                w.x = 0;
                w.y = 36;
                w.w = self.display.width;
                w.h = self.display.height.saturating_sub(36);
            }
        }
        Ok(())
    }

    fn set_window_geometry(&mut self, id: WindowId, x: i32, y: i32, w: u32, h: u32) -> Result<()> {
        self.calls.push(format!("set_geometry({:?},{x},{y},{w},{h})", id));
        if let Some(win) = self.windows.get_mut(&id) {
            win.x = x;
            win.y = y;
            if w > 0 {
                win.w = w;
            }
            if h > 0 {
                win.h = h;
            }
        }
        Ok(())
    }

    fn activate_window(&mut self, id: WindowId) -> Result<()> {
        self.calls.push(format!("activate_window({:?})", id));
        if let Some(prev) = self.focused.take() {
            if let Some(w) = self.windows.get_mut(&prev) {
                w.focused = false;
            }
        }
        if let Some(w) = self.windows.get_mut(&id) {
            w.focused = true;
            w.visible = true;
            if w.state == WindowState::Minimized {
                w.state = WindowState::Normal;
            }
            self.focused = Some(id);
        }
        Ok(())
    }

    fn set_strut(&mut self, id: WindowId, top: u32) -> Result<()> {
        self.calls.push(format!("set_strut({:?},{top})", id));
        Ok(())
    }

    fn request_close(&mut self, id: WindowId) -> Result<()> {
        self.calls.push(format!("request_close({:?})", id));
        self.events.push_back(DeskEvent::WinClose { win: id });
        Ok(())
    }

    fn list_windows(&self) -> Result<Vec<WindowInfo>> {
        let mut list: Vec<_> = self.windows.values().map(|w| self.info_of(w)).collect();
        list.sort_by_key(|w| w.id.0);
        Ok(list)
    }

    fn subscribe_windows(&mut self) -> Result<()> {
        self.calls.push("subscribe_windows".into());
        Ok(())
    }

    fn set_wm_policy(&mut self, desktop: bool) -> Result<()> {
        self.wm_policy_desktop = desktop;
        self.calls.push(format!("set_wm_policy({desktop})"));
        Ok(())
    }

    fn set_theme(&mut self, name: &str, color_scheme: &str, accent: u32) -> Result<()> {
        self.theme = (name.into(), color_scheme.into(), accent);
        self.calls.push(format!("set_theme({name},{color_scheme})"));
        Ok(())
    }

    fn notify(&mut self, title: &str, body: &str) -> Result<()> {
        self.notifications.push((title.into(), body.into()));
        self.calls.push(format!("notify({title})"));
        Ok(())
    }

    fn pointer_grab(&mut self, id: WindowId, enable: bool) -> Result<()> {
        self.calls.push(format!("pointer_grab({:?},{enable})", id));
        Ok(())
    }

    fn clipboard_get(&mut self) -> Result<String> {
        Ok(self.clipboard.clone())
    }

    fn clipboard_set(&mut self, text: &str) -> Result<()> {
        self.clipboard = text.to_string();
        Ok(())
    }

    fn wait_event(&mut self, _timeout: Duration) -> Result<Option<DeskEvent>> {
        self.time_us = self.time_us.saturating_add(16_000);
        Ok(self.events.pop_front())
    }

    fn time_us(&self) -> u64 {
        self.time_us
    }
}

#[allow(dead_code)]
fn _size_check(_: Size) {}
