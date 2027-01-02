use crate::{Rect, Size};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowId(pub i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowRole {
    Desktop,
    Panel,
    Normal,
    Dialog,
    Popup,
    Notification,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowState {
    Normal,
    Maximized,
    Minimized,
    Fullscreen,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowSpec {
    pub title: String,
    pub app_id: String,
    pub role: WindowRole,
    pub size: Size,
    pub position: Option<(i32, i32)>,
    pub decorated: bool,
    pub resizable: bool,
    pub maximizable: bool,
    pub minimizable: bool,
    pub focusable: bool,
    pub skip_taskbar: bool,
}

impl WindowSpec {
    pub fn normal(app_id: impl Into<String>, title: impl Into<String>, size: Size) -> Self {
        Self {
            title: title.into(),
            app_id: app_id.into(),
            role: WindowRole::Normal,
            size,
            position: None,
            decorated: true,
            resizable: true,
            maximizable: true,
            minimizable: true,
            focusable: true,
            skip_taskbar: false,
        }
    }

    pub fn desktop(app_id: impl Into<String>, size: Size) -> Self {
        Self {
            title: "Desktop".into(),
            app_id: app_id.into(),
            role: WindowRole::Desktop,
            size,
            position: Some((0, 0)),
            decorated: false,
            resizable: false,
            maximizable: false,
            minimizable: false,
            focusable: false,
            skip_taskbar: true,
        }
    }

    pub fn panel(app_id: impl Into<String>, size: Size) -> Self {
        Self {
            title: "Panel".into(),
            app_id: app_id.into(),
            role: WindowRole::Panel,
            size,
            position: Some((0, 0)),
            decorated: false,
            resizable: false,
            maximizable: false,
            minimizable: false,
            focusable: false,
            skip_taskbar: true,
        }
    }

    pub fn dialog(app_id: impl Into<String>, title: impl Into<String>, size: Size) -> Self {
        Self {
            title: title.into(),
            app_id: app_id.into(),
            role: WindowRole::Dialog,
            size,
            position: None,
            decorated: true,
            resizable: false,
            maximizable: false,
            minimizable: false,
            focusable: true,
            skip_taskbar: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowInfo {
    pub id: WindowId,
    pub title: String,
    pub app_id: String,
    pub geometry: Rect,
    pub state: WindowState,
    pub visible: bool,
}
