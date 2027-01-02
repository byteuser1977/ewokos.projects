#[cfg(any(target_arch = "aarch64", feature = "target_check"))]
mod imp {
    use crate::ffi::*;
    use osjs_core::{OsjsError, Rect, Result, WindowId, WindowInfo, WindowRole, WindowSpec, WindowState};
    use osjs_platform::{
        DeskBackend, DeskEvent, DisplayInfo, KeyEvent, PointerButton, SurfaceBuffer, SurfaceFlags,
    };
    use std::ffi::{c_char, c_void, CString};
    use std::time::Duration;

    pub struct EwokBackend {
        conn: *mut c_void,
        last_click: (u64, i32, i32, u8),
    }

    unsafe impl Send for EwokBackend {}

    struct EwokSurface {
        id: i32,
        width: u32,
        height: u32,
        stride: u32,
        pixels: *mut u32,
    }

    unsafe impl Send for EwokSurface {}

    impl SurfaceBuffer for EwokSurface {
        fn id(&self) -> u64 {
            self.id as u64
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
            unsafe { std::slice::from_raw_parts_mut(self.pixels, (self.stride as usize) * (self.height as usize)) }
        }
        fn sync(&mut self) {
            let p = unsafe { osjs_surface_pixels(self.id) };
            if !p.is_null() {
                self.pixels = p;
            }
        }
    }

    fn cstr(s: &str) -> CString {
        CString::new(s.replace('\0', " ")).unwrap_or_else(|_| CString::new("").unwrap())
    }

    fn ok(rc: i32) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(OsjsError::Backend(format!("desk call failed: {rc}")))
        }
    }

    impl EwokBackend {
        pub fn connect(path: &str) -> Result<Self> {
            let p = cstr(path);
            let conn = unsafe { osjs_desk_connect(p.as_ptr(), DESK_CONN_FLAG_SHELL | DESK_CONN_FLAG_WANT_TOUCH) };
            if conn.is_null() {
                return Err(OsjsError::Backend(format!("cannot connect to {path}")));
            }
            Ok(Self { conn, last_click: (0, 0, 0, 0) })
        }
    }

    impl Drop for EwokBackend {
        fn drop(&mut self) {
            if !self.conn.is_null() {
                unsafe { osjs_desk_disconnect(self.conn) };
                self.conn = std::ptr::null_mut();
            }
        }
    }

    impl DeskBackend for EwokBackend {
        fn display_info(&self) -> Result<DisplayInfo> {
            let mut d = OsjsDisplay::default();
            ok(unsafe { osjs_desk_get_display(self.conn, &mut d) })?;
            Ok(DisplayInfo { width: d.width, height: d.height, scale: d.scale, refresh_hz: d.refresh_hz })
        }

        fn create_surface(&mut self, width: u32, height: u32, flags: SurfaceFlags) -> Result<Box<dyn SurfaceBuffer>> {
            let mut s = OsjsSurface::default();
            let mut f = 0u32;
            if flags.alpha {
                f |= 1 << 1;
            } else {
                f |= 1 << 0;
            }
            if flags.double_buffer {
                f |= 1 << 2;
            }
            ok(unsafe { osjs_surface_create(self.conn, width, height, f, &mut s) })?;
            if s.pixels.is_null() {
                return Err(OsjsError::Backend("surface has no pixels".into()));
            }
            Ok(Box::new(EwokSurface {
                id: s.id,
                width: s.width,
                height: s.height,
                stride: s.stride,
                pixels: s.pixels,
            }))
        }

        fn commit(&mut self, surface: &mut dyn SurfaceBuffer, damage: &[Rect]) -> Result<()> {
            let r = damage.first().copied().unwrap_or(Rect::new(0, 0, surface.width(), surface.height()));
            let rc = unsafe {
                osjs_surface_commit(
                    self.conn,
                    surface.id() as i32,
                    r.x,
                    r.y,
                    r.w as i32,
                    r.h as i32,
                )
            };
            if rc == 0 {
                surface.sync();
                Ok(())
            } else {
                Err(OsjsError::Backend(format!("surface commit failed: {rc}")))
            }
        }

        fn destroy_surface(&mut self, surface: Box<dyn SurfaceBuffer>) -> Result<()> {
            ok(unsafe { osjs_surface_destroy(self.conn, surface.id() as i32) })
        }

        fn create_window(&mut self, surface: &dyn SurfaceBuffer, spec: &WindowSpec) -> Result<WindowId> {
            let title = cstr(&spec.title);
            let app_id = cstr(&spec.app_id);
            let (win_type, flags) = window_type_flags(spec);
            let req = OsjsWinCreate {
                surface_id: surface.id() as i32,
                win_type,
                flags,
                x: spec.position.map(|p| p.0).unwrap_or(-1),
                y: spec.position.map(|p| p.1).unwrap_or(-1),
                width: spec.size.width,
                height: spec.size.height,
                title: title.as_ptr(),
                app_id: app_id.as_ptr(),
            };
            let mut conf = OsjsWinConf::default();
            ok(unsafe { osjs_win_create(self.conn, &req, &mut conf) })?;
            Ok(WindowId(conf.win_id))
        }

        fn destroy_window(&mut self, id: WindowId) -> Result<()> {
            ok(unsafe { osjs_win_destroy(self.conn, id.0) })
        }

        fn show_window(&mut self, id: WindowId, show: bool) -> Result<()> {
            ok(unsafe { osjs_win_show(self.conn, id.0, show as i32) })
        }

        fn set_window_title(&mut self, id: WindowId, title: &str) -> Result<()> {
            let t = cstr(title);
            ok(unsafe { osjs_win_set_title(self.conn, id.0, t.as_ptr()) })
        }

        fn set_window_surface(&mut self, id: WindowId, surface: &dyn SurfaceBuffer) -> Result<()> {
            ok(unsafe { osjs_win_set_surface(self.conn, id.0, surface.id() as i32) })
        }

        fn set_window_state(&mut self, id: WindowId, state: WindowState) -> Result<()> {
            let s = match state {
                WindowState::Normal => 0,
                WindowState::Maximized => 1,
                WindowState::Minimized => 2,
                WindowState::Fullscreen => 3,
            };
            ok(unsafe { osjs_win_set_state(self.conn, id.0, s) })
        }

        fn set_window_geometry(&mut self, id: WindowId, x: i32, y: i32, w: u32, h: u32) -> Result<()> {
            ok(unsafe { osjs_win_set_geometry(self.conn, id.0, x, y, w, h) })
        }

        fn activate_window(&mut self, id: WindowId) -> Result<()> {
            ok(unsafe { osjs_win_activate(self.conn, id.0) })
        }

        fn set_strut(&mut self, id: WindowId, top: u32) -> Result<()> {
            ok(unsafe { osjs_win_set_strut(self.conn, id.0, top) })
        }

        fn request_close(&mut self, id: WindowId) -> Result<()> {
            ok(unsafe { osjs_win_request_close(self.conn, id.0) })
        }

        fn list_windows(&self) -> Result<Vec<WindowInfo>> {
            let mut buf = [OsjsWinInfo::default(); 64];
            let mut total = 0u32;
            ok(unsafe { osjs_win_list(self.conn, buf.as_mut_ptr(), buf.len() as u32, &mut total) })?;
            let n = (total as usize).min(buf.len());
            let mut out = Vec::with_capacity(n);
            for info in buf.iter().take(n) {
                let title = c_bytes(&info.title);
                let app_id = c_bytes(&info.app_id);
                out.push(WindowInfo {
                    id: WindowId(info.win_id),
                    title,
                    app_id,
                    geometry: Rect::new(info.x, info.y, info.width.max(0) as u32, info.height.max(0) as u32),
                    state: match info.state {
                        1 => WindowState::Maximized,
                        2 => WindowState::Minimized,
                        3 => WindowState::Fullscreen,
                        _ => WindowState::Normal,
                    },
                    visible: info.mapped != 0,
                });
            }
            Ok(out)
        }

        fn subscribe_windows(&mut self) -> Result<()> {
            ok(unsafe { osjs_win_subscribe(self.conn, 1) })
        }

        fn set_wm_policy(&mut self, desktop: bool) -> Result<()> {
            let mode = if desktop { 0 } else { 1 };
            ok(unsafe { osjs_set_wm_policy(self.conn, mode, 1 << 0) })
        }

        fn set_theme(&mut self, name: &str, color_scheme: &str, accent: u32) -> Result<()> {
            let n = cstr(name);
            let scheme = if color_scheme == "dark" { 1 } else { 0 };
            ok(unsafe { osjs_set_theme(self.conn, n.as_ptr(), scheme, accent) })
        }

        fn notify(&mut self, title: &str, body: &str) -> Result<()> {
            let t = cstr(title);
            let b = cstr(body);
            ok(unsafe { osjs_notify(self.conn, t.as_ptr(), b.as_ptr()) })
        }

        fn pointer_grab(&mut self, id: WindowId, enable: bool) -> Result<()> {
            ok(unsafe { osjs_pointer_grab(self.conn, id.0, enable as i32) })
        }

        fn clipboard_get(&mut self) -> Result<String> {
            let mut buf = [0u8; 1024];
            let rc = unsafe { osjs_clipboard_get(self.conn, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) };
            if rc < 0 {
                return Err(OsjsError::Backend("clipboard get failed".into()));
            }
            let n = (rc as usize).min(buf.len());
            Ok(String::from_utf8_lossy(&buf[..n]).to_string())
        }

        fn clipboard_set(&mut self, text: &str) -> Result<()> {
            let t = cstr(text);
            ok(unsafe { osjs_clipboard_set(self.conn, t.as_ptr()) })
        }

        fn wait_event(&mut self, timeout: Duration) -> Result<Option<DeskEvent>> {
            let mut ev = OsjsEvent::default();
            let rc = unsafe { osjs_wait_event(self.conn, &mut ev, timeout.as_millis() as i32) };
            if rc <= 0 {
                return Ok(None);
            }
            let win = WindowId(ev.win_id);
            let event = match ev.ev_type {
                0x8001 => DeskEvent::WinConfigure {
                    win,
                    x: ev.x,
                    y: ev.y,
                    w: ev.width.max(0) as u32,
                    h: ev.height.max(0) as u32,
                },
                0x8002 => DeskEvent::WinClose { win },
                0x8003 => DeskEvent::WinFocus { win, focused: true },
                0x8004 => DeskEvent::WinFocus { win, focused: false },
                0x8005 => DeskEvent::WinState {
                    win,
                    state: match ev.u0 {
                        1 => WindowState::Maximized,
                        2 => WindowState::Minimized,
                        3 => WindowState::Fullscreen,
                        _ => WindowState::Normal,
                    },
                },
                0x8006 => DeskEvent::FrameDone { win },
                0x8007 => DeskEvent::WinInfo,
                0x8008 => DeskEvent::DisplayChanged,
                0x800A => DeskEvent::ThemeChanged,
                0x8010 => DeskEvent::PointerEnter { win, x: ev.x, y: ev.y },
                0x8011 => DeskEvent::PointerLeave { win },
                0x8012 => DeskEvent::PointerMotion { win, x: ev.x, y: ev.y, dx: ev.i0, dy: ev.i1 },
                0x8013 => {
                    let now = unsafe { osjs_time_us() };
                    let clicks = if now.saturating_sub(self.last_click.0) < 400_000
                        && (self.last_click.1 - ev.x).abs() <= 6
                        && (self.last_click.2 - ev.y).abs() <= 6
                    {
                        self.last_click.3.saturating_add(1).min(2)
                    } else {
                        1
                    };
                    self.last_click = (now, ev.x, ev.y, clicks);
                    DeskEvent::PointerButton {
                        win,
                        x: ev.x,
                        y: ev.y,
                        button: match ev.u0 & 0x7 {
                            1 => PointerButton::Left,
                            2 => PointerButton::Middle,
                            4 => PointerButton::Right,
                            _ => PointerButton::Other,
                        },
                        pressed: (ev.buttons & ev.u0) != 0,
                        clicks,
                    }
                }
                0x8014 => DeskEvent::PointerAxis { win, x: ev.x, y: ev.y, delta: ev.i0 },
                0x8020 => DeskEvent::KeyPress {
                    win,
                    key: KeyEvent { keycode: ev.u0, modifiers: ev.u1, repeat: ev.i0.max(0) as u32 },
                },
                0x8021 => DeskEvent::KeyRelease {
                    win,
                    key: KeyEvent { keycode: ev.u0, modifiers: ev.u1, repeat: ev.i0.max(0) as u32 },
                },
                0x8022 => DeskEvent::TextInput { win, text: c_bytes(&ev.text) },
                _ => return Ok(None),
            };
            Ok(Some(event))
        }

        fn time_us(&self) -> u64 {
            unsafe { osjs_time_us() }
        }
    }

    fn c_bytes(buf: &[u8]) -> String {
        let n = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..n]).to_string()
    }

    fn window_type_flags(spec: &WindowSpec) -> (u32, u32) {
        let mut flags = 0u32;
        if spec.decorated {
            flags |= 1 << 0;
        }
        if spec.resizable {
            flags |= 1 << 1;
        }
        if spec.maximizable {
            flags |= 1 << 2;
        }
        if spec.minimizable {
            flags |= 1 << 3;
        }
        if !spec.focusable {
            flags |= 1 << 5;
        } else if matches!(spec.role, WindowRole::Normal | WindowRole::Dialog) {
            flags |= 1 << 11;
        }
        if spec.skip_taskbar {
            flags |= 1 << 10;
        }
        if spec.position.is_some() {
            flags |= 1 << 9;
        }
        let ty = match spec.role {
            WindowRole::Desktop => 5,
            WindowRole::Panel => 4,
            WindowRole::Normal => 0,
            WindowRole::Dialog => 1,
            WindowRole::Popup => 2,
            WindowRole::Notification => 6,
        };
        (ty, flags)
    }

}

#[cfg(any(target_arch = "aarch64", feature = "target_check"))]
pub use imp::EwokBackend;

#[cfg(not(any(target_arch = "aarch64", feature = "target_check")))]
mod stub {
    use osjs_core::{OsjsError, Rect, Result, WindowId, WindowInfo, WindowSpec, WindowState};
    use osjs_platform::{
        DeskBackend, DeskEvent, DisplayInfo, SurfaceBuffer, SurfaceFlags,
    };
    use std::time::Duration;

    /// Host stub: the real backend is only linked on the EwokOS AArch64 target.
    pub struct EwokBackend;

    impl EwokBackend {
        pub fn connect(_path: &str) -> Result<Self> {
            Err(OsjsError::Backend("EwokOS backend is only available on aarch64 target".into()))
        }
    }

    impl DeskBackend for EwokBackend {
        fn display_info(&self) -> Result<DisplayInfo> { Err(OsjsError::Backend("host stub".into())) }
        fn create_surface(&mut self, _w: u32, _h: u32, _f: SurfaceFlags) -> Result<Box<dyn SurfaceBuffer>> { Err(OsjsError::Backend("host stub".into())) }
        fn commit(&mut self, _s: &mut dyn SurfaceBuffer, _d: &[Rect]) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn destroy_surface(&mut self, _s: Box<dyn SurfaceBuffer>) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn create_window(&mut self, _s: &dyn SurfaceBuffer, _spec: &WindowSpec) -> Result<WindowId> { Err(OsjsError::Backend("host stub".into())) }
        fn destroy_window(&mut self, _id: WindowId) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn show_window(&mut self, _id: WindowId, _show: bool) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_window_title(&mut self, _id: WindowId, _title: &str) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_window_surface(&mut self, _id: WindowId, _surface: &dyn SurfaceBuffer) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_window_state(&mut self, _id: WindowId, _state: WindowState) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_window_geometry(&mut self, _id: WindowId, _x: i32, _y: i32, _w: u32, _h: u32) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn activate_window(&mut self, _id: WindowId) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_strut(&mut self, _id: WindowId, _top: u32) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn request_close(&mut self, _id: WindowId) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn list_windows(&self) -> Result<Vec<WindowInfo>> { Err(OsjsError::Backend("host stub".into())) }
        fn subscribe_windows(&mut self) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_wm_policy(&mut self, _desktop: bool) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn set_theme(&mut self, _name: &str, _scheme: &str, _accent: u32) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn notify(&mut self, _title: &str, _body: &str) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn pointer_grab(&mut self, _id: WindowId, _enable: bool) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn clipboard_get(&mut self) -> Result<String> { Err(OsjsError::Backend("host stub".into())) }
        fn clipboard_set(&mut self, _text: &str) -> Result<()> { Err(OsjsError::Backend("host stub".into())) }
        fn wait_event(&mut self, _timeout: Duration) -> Result<Option<DeskEvent>> { Err(OsjsError::Backend("host stub".into())) }
        fn time_us(&self) -> u64 { 0 }
    }
}

#[cfg(not(any(target_arch = "aarch64", feature = "target_check")))]
pub use stub::EwokBackend;
