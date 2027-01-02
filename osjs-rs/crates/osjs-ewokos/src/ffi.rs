//! Raw C ABI declarations for `platform/ewokos/osjs_bridge.c`.

use std::ffi::{c_char, c_void};

pub const DESK_CONN_FLAG_SHELL: u32 = 1 << 1;
pub const DESK_CONN_FLAG_WANT_TOUCH: u32 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OsjsDisplay {
    pub width: u32,
    pub height: u32,
    pub scale: u32,
    pub refresh_hz: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OsjsSurface {
    pub id: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixels: *mut u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OsjsWinCreate {
    pub surface_id: i32,
    pub win_type: u32,
    pub flags: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub title: *const c_char,
    pub app_id: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct OsjsWinConf {
    pub win_id: i32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsjsEvent {
    pub ev_type: u32,
    pub win_id: i32,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub i0: i32,
    pub i1: i32,
    pub i2: i32,
    pub i3: i32,
    pub u0: u32,
    pub u1: u32,
    pub buttons: u32,
    pub text: [u8; 64],
}

impl Default for OsjsEvent {
    fn default() -> Self {
        Self {
            ev_type: 0,
            win_id: 0,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            i0: 0,
            i1: 0,
            i2: 0,
            i3: 0,
            u0: 0,
            u1: 0,
            buttons: 0,
            text: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OsjsWinInfo {
    pub win_id: i32,
    pub win_type: u32,
    pub state: u32,
    pub flags: u32,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub focused: u32,
    pub mapped: u32,
    pub title: [u8; 64],
    pub app_id: [u8; 64],
}

impl Default for OsjsWinInfo {
    fn default() -> Self {
        Self {
            win_id: 0,
            win_type: 0,
            state: 0,
            flags: 0,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            focused: 0,
            mapped: 0,
            title: [0; 64],
            app_id: [0; 64],
        }
    }
}

extern "C" {
    pub fn osjs_desk_connect(path: *const c_char, flags: u32) -> *mut c_void;
    pub fn osjs_desk_disconnect(conn: *mut c_void);
    pub fn osjs_desk_get_display(conn: *mut c_void, out: *mut OsjsDisplay) -> i32;
    pub fn osjs_surface_create(
        conn: *mut c_void,
        width: u32,
        height: u32,
        flags: u32,
        out: *mut OsjsSurface,
    ) -> i32;
    pub fn osjs_surface_destroy(conn: *mut c_void, surface_id: i32) -> i32;
    pub fn osjs_surface_commit(
        conn: *mut c_void,
        surface_id: i32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> i32;
    pub fn osjs_surface_pixels(surface_id: i32) -> *mut u32;
    pub fn osjs_win_create(
        conn: *mut c_void,
        req: *const OsjsWinCreate,
        out: *mut OsjsWinConf,
    ) -> i32;
    pub fn osjs_win_destroy(conn: *mut c_void, win_id: i32) -> i32;
    pub fn osjs_win_show(conn: *mut c_void, win_id: i32, show: i32) -> i32;
    pub fn osjs_win_set_title(conn: *mut c_void, win_id: i32, title: *const c_char) -> i32;
    pub fn osjs_win_set_surface(conn: *mut c_void, win_id: i32, surface_id: i32) -> i32;
    pub fn osjs_win_set_state(conn: *mut c_void, win_id: i32, state: u32) -> i32;
    pub fn osjs_win_set_geometry(
        conn: *mut c_void,
        win_id: i32,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> i32;
    pub fn osjs_win_activate(conn: *mut c_void, win_id: i32) -> i32;
    pub fn osjs_win_set_strut(conn: *mut c_void, win_id: i32, top: u32) -> i32;
    pub fn osjs_win_request_close(conn: *mut c_void, win_id: i32) -> i32;
    pub fn osjs_win_list(
        conn: *mut c_void,
        out: *mut OsjsWinInfo,
        cap: u32,
        total: *mut u32,
    ) -> i32;
    pub fn osjs_win_subscribe(conn: *mut c_void, enable: i32) -> i32;
    pub fn osjs_set_wm_policy(conn: *mut c_void, mode: u32, flags: u32) -> i32;
    pub fn osjs_set_theme(
        conn: *mut c_void,
        name: *const c_char,
        scheme: u32,
        accent: u32,
    ) -> i32;
    pub fn osjs_notify(conn: *mut c_void, title: *const c_char, body: *const c_char) -> i32;
    pub fn osjs_pointer_grab(conn: *mut c_void, win_id: i32, enable: i32) -> i32;
    pub fn osjs_clipboard_set(conn: *mut c_void, text: *const c_char) -> i32;
    pub fn osjs_clipboard_get(conn: *mut c_void, out: *mut c_char, cap: u32) -> i32;
    pub fn osjs_wait_event(conn: *mut c_void, out: *mut OsjsEvent, timeout_ms: i32) -> i32;
    pub fn osjs_time_us() -> u64;
    pub fn osjs_sleep_ms(ms: u32);
    pub fn osjs_klog(text: *const c_char);
}
