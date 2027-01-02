use osjs_apps::{create, App, AppAction, AppContext, AppEvent};
use osjs_core::{
    Color, EntryPoint, OsjsError, PackageRegistry, Rect, Result, Settings, Size, Theme, Vfs,
    WindowId, WindowRole, WindowSpec, WindowState,
};
use osjs_packages::builtin_registry;
use osjs_platform::{
    DeskBackend, DeskEvent, DisplayInfo, PointerButton, SurfaceBuffer, SurfaceFlags,
};
use osjs_render::{ImageStore, TextEngine};
use osjs_ui::{FrameRenderer, HitMap, Style, View};
use std::time::Duration;

struct ShellWindow {
    id: WindowId,
    surface: Box<dyn SurfaceBuffer>,
    geometry: Rect,
}

struct AppWindow {
    app: Box<dyn App>,
    id: WindowId,
    surface: Box<dyn SurfaceBuffer>,
    title: String,
    geometry: Rect,
    hits: HitMap,
    size: Size,
    dirty: bool,
}

pub struct Session<B: DeskBackend> {
    pub backend: B,
    pub display: DisplayInfo,
    pub settings: Settings,
    pub theme: Theme,
    pub vfs: Box<dyn Vfs>,
    pub registry: PackageRegistry,
    pub text: Box<dyn TextEngine>,
    pub images: ImageStore,
    pub renderer: Box<dyn FrameRenderer>,
    desktop: ShellWindow,
    panel: ShellWindow,
    launcher: Option<ShellWindow>,
    settings_dialog: Option<ShellWindow>,
    apps: Vec<AppWindow>,
    focused: Option<WindowId>,
    desktop_hits: HitMap,
    panel_hits: HitMap,
    launcher_hits: HitMap,
    settings_hits: HitMap,
    dirty_desktop: bool,
    dirty_panel: bool,
    dirty_launcher: bool,
    dirty_settings: bool,
    panel_height: u32,
}

impl<B: DeskBackend> Session<B> {
    pub fn new(
        mut backend: B,
        vfs: Box<dyn Vfs>,
        settings: Settings,
        theme: Theme,
        text: Box<dyn TextEngine>,
        renderer: Box<dyn FrameRenderer>,
    ) -> Result<Self> {
        let display = backend.display_info()?;
        let screen = Size::new(display.width, display.height);
        let panel_height = ((settings.panel_height as f32) * display.scale_factor()).round().max(24.0) as u32;
        backend.set_wm_policy(true)?;
        let accent = Color::parse(&settings.accent).map(|c| c.0).unwrap_or(0);
        backend.set_theme(&settings.desk_theme, &settings.color_scheme, accent)?;

        let desktop_surface = backend.create_surface(
            screen.width,
            screen.height,
            SurfaceFlags { alpha: false, double_buffer: false },
        )?;
        let desktop_id = backend.create_window(
            &*desktop_surface,
            &WindowSpec::desktop("osjs-desktop", screen),
        )?;
        backend.show_window(desktop_id, true)?;

        let panel_surface = backend.create_surface(
            screen.width,
            panel_height,
            SurfaceFlags { alpha: false, double_buffer: true },
        )?;
        let panel_id = backend.create_window(
            &*panel_surface,
            &WindowSpec::panel("osjs-panel", Size::new(screen.width, panel_height)),
        )?;
        backend.show_window(panel_id, true)?;
        backend.set_strut(panel_id, panel_height)?;

        let mut images = ImageStore::new();
        let _ = images.load(&settings.wallpaper);

        let mut session = Self {
            backend,
            display,
            settings,
            theme,
            vfs,
            registry: builtin_registry(),
            text,
            images,
            renderer,
            desktop: ShellWindow {
                id: desktop_id,
                surface: desktop_surface,
                geometry: Rect::new(0, 0, screen.width, screen.height),
            },
            panel: ShellWindow {
                id: panel_id,
                surface: panel_surface,
                geometry: Rect::new(0, 0, screen.width, panel_height),
            },
            launcher: None,
            settings_dialog: None,
            apps: Vec::new(),
            focused: None,
            desktop_hits: HitMap::default(),
            panel_hits: HitMap::default(),
            launcher_hits: HitMap::default(),
            settings_hits: HitMap::default(),
            dirty_desktop: true,
            dirty_panel: true,
            dirty_launcher: false,
            dirty_settings: false,
            panel_height,
        };
        session.render_dirty()?;
        Ok(session)
    }

    pub fn with_registry(mut self, registry: PackageRegistry) -> Self {
        self.registry = registry;
        self
    }

    pub fn desktop_id(&self) -> WindowId {
        self.desktop.id
    }

    pub fn panel_id(&self) -> WindowId {
        self.panel.id
    }

    pub fn launcher_id(&self) -> Option<WindowId> {
        self.launcher.as_ref().map(|w| w.id)
    }

    pub fn settings_id(&self) -> Option<WindowId> {
        self.settings_dialog.as_ref().map(|w| w.id)
    }

    pub fn app_windows(&self) -> Vec<(WindowId, String)> {
        self.apps.iter().map(|a| (a.id, a.title.clone())).collect()
    }

    pub fn focused_window(&self) -> Option<WindowId> {
        self.focused
    }

    fn window_geometry(&self, id: WindowId) -> Option<Rect> {
        self.backend
            .list_windows()
            .ok()?
            .into_iter()
            .find(|w| w.id == id)
            .map(|w| w.geometry)
    }

    fn local_point(&self, win: WindowId, x: i32, y: i32) -> (i32, i32) {
        let g = if win == self.desktop.id {
            self.desktop.geometry
        } else if win == self.panel.id {
            self.panel.geometry
        } else if let Some(w) = self.launcher.as_ref().filter(|w| w.id == win) {
            w.geometry
        } else if let Some(w) = self.settings_dialog.as_ref().filter(|w| w.id == win) {
            w.geometry
        } else if let Some(a) = self.apps.iter().find(|a| a.id == win) {
            a.geometry
        } else {
            Rect::default()
        };
        (x - g.x, y - g.y)
    }

    pub fn launch_app(&mut self, app_id: &str, args: Vec<String>) -> Result<WindowId> {
        let (title, size, builtin_id) = match self.registry.get(app_id) {
            Some(m) => {
                let id = match &m.entry {
                    EntryPoint::Builtin { id } => id.clone(),
                    EntryPoint::Exec { .. } => {
                        return Err(OsjsError::Package(format!(
                            "external app '{app_id}' is not supported in this MVP"
                        )))
                    }
                };
                (
                    m.name.clone(),
                    Size::new(m.window.width.max(320), m.window.height.max(240)),
                    id,
                )
            }
            None => (app_id.to_string(), Size::new(800, 560), app_id.to_string()),
        };
        let mut app = create(&builtin_id)
            .ok_or_else(|| OsjsError::NotFound(format!("application '{app_id}'")))?;
        let home = self.settings.home.clone();
        let mut ctx = AppContext {
            vfs: self.vfs.as_mut(),
            home: &home,
            args: &args,
            actions: Vec::new(),
        };
        app.init(&mut ctx)?;
        let actions = ctx.actions;

        let surface = self.backend.create_surface(
            size.width,
            size.height,
            SurfaceFlags { alpha: false, double_buffer: true },
        )?;
        let spec = WindowSpec::normal(app_id, title.clone(), size);
        let id = self.backend.create_window(&*surface, &spec)?;
        self.backend.show_window(id, true)?;
        let geometry = self.window_geometry(id).unwrap_or(Rect::new(40, 40, size.width, size.height));
        self.apps.push(AppWindow {
            app,
            id,
            surface,
            title,
            geometry,
            hits: HitMap::default(),
            size,
            dirty: true,
        });
        self.focused = Some(id);
        self.backend.activate_window(id)?;
        self.dirty_panel = true;
        self.handle_actions(actions, Some(id));
        self.render_dirty()?;
        Ok(id)
    }

    pub fn focus_window(&mut self, id: WindowId) -> Result<()> {
        if self.apps.iter().any(|a| a.id == id) {
            self.backend.activate_window(id)?;
            self.focused = Some(id);
            self.dirty_panel = true;
            self.render_dirty()?;
        }
        Ok(())
    }

    pub fn minimize_window(&mut self, id: WindowId) -> Result<()> {
        if self.apps.iter().any(|a| a.id == id) {
            self.backend.set_window_state(id, WindowState::Minimized)?;
            if self.focused == Some(id) {
                self.focused = None;
            }
            self.dirty_panel = true;
            self.render_dirty()?;
        }
        Ok(())
    }

    pub fn toggle_maximize(&mut self, id: WindowId) -> Result<()> {
        if let Some(app) = self.apps.iter().find(|a| a.id == id) {
            let target = if app.geometry.w >= self.display.width && app.geometry.h + self.panel_height >= self.display.height {
                WindowState::Normal
            } else {
                WindowState::Maximized
            };
            self.backend.set_window_state(id, target)?;
            let geometry = self
                .window_geometry(id)
                .unwrap_or(Rect::new(0, self.panel_height as i32, self.display.width, self.display.height - self.panel_height));
            if let Some(app) = self.apps.iter_mut().find(|a| a.id == id) {
                app.geometry = geometry;
                app.dirty = true;
            }
            self.render_dirty()?;
        }
        Ok(())
    }

    pub fn close_window(&mut self, id: WindowId) -> Result<()> {
        if let Some(pos) = self.apps.iter().position(|a| a.id == id) {
            let app = self.apps.remove(pos);
            let _ = self.backend.destroy_window(app.id);
            let _ = self.backend.destroy_surface(app.surface);
            if self.focused == Some(id) {
                self.focused = self.apps.last().map(|a| a.id);
            }
            self.dirty_panel = true;
            self.render_dirty()?;
            return Ok(());
        }
        if self.launcher.as_ref().map(|w| w.id) == Some(id) {
            self.close_launcher()?;
        } else if self.settings_dialog.as_ref().map(|w| w.id) == Some(id) {
            self.close_settings()?;
        }
        Ok(())
    }

    fn open_launcher(&mut self) -> Result<()> {
        if self.launcher.is_some() {
            return Ok(());
        }
        let count = self.registry.list().len() as u32;
        let h = 52 + count * 38;
        let w = 260;
        let surface = self.backend.create_surface(
            w,
            h,
            SurfaceFlags { alpha: true, double_buffer: true },
        )?;
        let spec = WindowSpec {
            title: "Applications".into(),
            app_id: "osjs-launcher".into(),
            role: WindowRole::Popup,
            size: Size::new(w, h),
            position: Some((8, self.panel_height as i32)),
            decorated: false,
            resizable: false,
            maximizable: false,
            minimizable: false,
            focusable: false,
            skip_taskbar: true,
        };
        let id = self.backend.create_window(&*surface, &spec)?;
        self.backend.show_window(id, true)?;
        let _ = self.backend.pointer_grab(id, true);
        let geometry = self.window_geometry(id).unwrap_or(Rect::new(8, self.panel_height as i32, w, h));
        self.launcher = Some(ShellWindow { id, surface, geometry });
        self.dirty_launcher = true;
        self.render_dirty()?;
        Ok(())
    }

    fn close_launcher(&mut self) -> Result<()> {
        if let Some(w) = self.launcher.take() {
            let _ = self.backend.pointer_grab(w.id, false);
            let _ = self.backend.destroy_window(w.id);
            let _ = self.backend.destroy_surface(w.surface);
        }
        Ok(())
    }

    fn open_settings(&mut self) -> Result<()> {
        if self.settings_dialog.is_some() {
            return Ok(());
        }
        let w = 360;
        let h = 280;
        let surface = self.backend.create_surface(
            w,
            h,
            SurfaceFlags { alpha: false, double_buffer: true },
        )?;
        let spec = WindowSpec::dialog("osjs-settings", "Settings", Size::new(w, h));
        let id = self.backend.create_window(&*surface, &spec)?;
        self.backend.show_window(id, true)?;
        let geometry = self.window_geometry(id).unwrap_or(Rect::new(100, 100, w, h));
        self.settings_dialog = Some(ShellWindow { id, surface, geometry });
        self.dirty_settings = true;
        self.render_dirty()?;
        Ok(())
    }

    fn close_settings(&mut self) -> Result<()> {
        if let Some(w) = self.settings_dialog.take() {
            let _ = self.backend.destroy_window(w.id);
            let _ = self.backend.destroy_surface(w.surface);
        }
        Ok(())
    }

    fn handle_actions(&mut self, actions: Vec<AppAction>, source: Option<WindowId>) {
        for action in actions {
            match action {
                AppAction::Close => {
                    if let Some(id) = source {
                        let _ = self.close_window(id);
                    }
                }
                AppAction::SetTitle(title) => {
                    if let Some(id) = source {
                        let _ = self.backend.set_window_title(id, &title);
                        if let Some(app) = self.apps.iter_mut().find(|a| a.id == id) {
                            app.title = title;
                        }
                        self.dirty_panel = true;
                    }
                }
                AppAction::OpenEditor(path) => {
                    let _ = self.launch_app("editor", vec![path]);
                }
                AppAction::OpenTerminal(cwd) => {
                    let _ = self.launch_app("terminal", vec![cwd]);
                }
                AppAction::SetTheme(name) => {
                    self.settings.theme = name;
                    self.theme = Theme::by_name(&self.settings.theme);
                    let accent = Color::parse(&self.settings.accent).map(|c| c.0).unwrap_or(0);
                    let _ = self
                        .backend
                        .set_theme(&self.settings.desk_theme, &self.settings.color_scheme, accent);
                    self.mark_all_dirty();
                    self.persist_settings();
                }
                AppAction::SetWallpaper(path) => {
                    self.settings.wallpaper = path.clone();
                    let _ = self.images.load(&path);
                    self.dirty_desktop = true;
                    self.persist_settings();
                }
                AppAction::Notify { title, body } => {
                    let _ = self.backend.notify(&title, &body);
                }
            }
        }
    }

    fn persist_settings(&mut self) {
        let path = format!("{}/.osjs/settings.json", self.settings.home.trim_end_matches('/'));
        if let Ok(text) = serde_json::to_string_pretty(&self.settings) {
            let _ = self.vfs.write(&path, text.as_bytes());
        }
    }

    fn mark_all_dirty(&mut self) {
        self.dirty_desktop = true;
        self.dirty_panel = true;
        self.dirty_launcher = self.launcher.is_some();
        self.dirty_settings = self.settings_dialog.is_some();
        for app in &mut self.apps {
            app.dirty = true;
        }
    }

    fn desktop_view(&self) -> View {
        let mut children = vec![View::Image {
            style: Style::new(),
            path: self.settings.wallpaper.clone(),
        }];
        let icons = [
            ("desk:files", "F", "Files"),
            ("desk:editor", "E", "Editor"),
            ("desk:terminal", "T", "Terminal"),
        ];
        for (i, (id, glyph, label)) in icons.iter().enumerate() {
            children.push(
                View::icon(*id, *glyph, *label).with_style(
                    Style::new().size(92, 92).pos(24 + i as i32 * 112, self.panel_height as i32 + 20),
                ),
            );
        }
        View::Stack {
            style: Style::new().bg(self.theme.desktop_bg),
            children,
        }
    }

    fn panel_view(&self) -> View {
        let mut children = vec![View::button("panel:start", "OS.js")];
        for (id, title) in self.app_windows() {
            children.push(View::button(format!("panel:task:{}", id.0), title));
        }
        children.push(View::spacer());
        children.push(View::button("panel:settings", "Settings"));
        children.push(
            View::Text {
                style: Style::new().pad_xy(8, 6),
                text: "OS.js Rust".into(),
                size: Some(self.theme.small_size),
                color: Some(self.theme.panel_fg),
                bold: false,
                align: osjs_render::TextAlign::Left,
            },
        );
        View::Row {
            style: Style::new().gap(6).pad_xy(6, 4).bg(self.theme.panel_bg),
            children,
        }
    }

    fn launcher_view(&self) -> View {
        let mut children = vec![View::text("Applications")
            .with_style(Style::new().pad_xy(8, 6).bg(self.theme.surface_alt))];
        for manifest in self.registry.list() {
            children.push(View::button(
                format!("launcher:{}", manifest.id),
                manifest.name.clone(),
            ));
        }
        View::Column {
            style: Style::new().gap(4).pad(6).bg(self.theme.surface),
            children,
        }
    }

    fn settings_view(&self) -> View {
        View::Column {
            style: Style::new().gap(8).pad(12).bg(self.theme.window_bg),
            children: vec![
                View::text("Desktop Settings").with_style(Style::new().pad_xy(4, 4)),
                View::text(format!("Theme: {}", self.settings.theme)),
                View::button("settings:theme:standard", "Use Standard Theme"),
                View::button("settings:theme:dark", "Use Dark Theme"),
                View::text(format!("Wallpaper: {}", self.settings.wallpaper)),
                View::button("settings:wallpaper:default", "Use Default Wallpaper"),
                View::spacer(),
                View::button("settings:close", "Close"),
            ],
        }
    }

    pub fn render_dirty(&mut self) -> Result<()> {
        if self.dirty_desktop {
            let view = self.desktop_view();
            let w = self.desktop.geometry.w;
            let h = self.desktop.geometry.h;
            let hits = self.renderer.render(
                self.desktop.surface.as_mut(),
                &view,
                &self.theme,
                self.text.as_ref(),
                &self.images,
            );
            self.desktop_hits = hits;
            self.backend.commit(self.desktop.surface.as_mut(), &[Rect::new(0, 0, w, h)])?;
            self.dirty_desktop = false;
        }
        if self.dirty_panel {
            let view = self.panel_view();
            let w = self.panel.geometry.w;
            let h = self.panel.geometry.h;
            let hits = self.renderer.render(
                self.panel.surface.as_mut(),
                &view,
                &self.theme,
                self.text.as_ref(),
                &self.images,
            );
            self.panel_hits = hits;
            self.backend.commit(self.panel.surface.as_mut(), &[Rect::new(0, 0, w, h)])?;
            self.dirty_panel = false;
        }
        if self.dirty_launcher {
            let view = self.launcher_view();
            if let Some(win) = self.launcher.as_mut() {
                let w = win.geometry.w;
                let h = win.geometry.h;
                let hits = self.renderer.render(
                    win.surface.as_mut(),
                    &view,
                    &self.theme,
                    self.text.as_ref(),
                    &self.images,
                );
                self.launcher_hits = hits;
                self.backend.commit(win.surface.as_mut(), &[Rect::new(0, 0, w, h)])?;
            }
            self.dirty_launcher = false;
        }
        if self.dirty_settings {
            let view = self.settings_view();
            if let Some(win) = self.settings_dialog.as_mut() {
                let w = win.geometry.w;
                let h = win.geometry.h;
                let hits = self.renderer.render(
                    win.surface.as_mut(),
                    &view,
                    &self.theme,
                    self.text.as_ref(),
                    &self.images,
                );
                self.settings_hits = hits;
                self.backend.commit(win.surface.as_mut(), &[Rect::new(0, 0, w, h)])?;
            }
            self.dirty_settings = false;
        }
        for i in 0..self.apps.len() {
            if !self.apps[i].dirty {
                continue;
            }
            let view = self.apps[i].app.view(&self.theme, self.apps[i].size);
            let w = self.apps[i].size.width;
            let h = self.apps[i].size.height;
            let hits = self.renderer.render(
                self.apps[i].surface.as_mut(),
                &view,
                &self.theme,
                self.text.as_ref(),
                &self.images,
            );
            self.apps[i].hits = hits;
            self.backend.commit(self.apps[i].surface.as_mut(), &[Rect::new(0, 0, w, h)])?;
            self.apps[i].dirty = false;
        }
        Ok(())
    }

    pub fn handle_event(&mut self, ev: DeskEvent) -> Result<()> {
        match ev {
            DeskEvent::PointerButton { win, x, y, button, pressed, clicks } => {
                if !pressed {
                    return Ok(());
                }
                let (lx, ly) = self.local_point(win, x, y);
                if win == self.desktop.id {
                    if let Some(id) = self.desktop_hits.hit(lx, ly).map(|s| s.to_string()) {
                        match id.as_str() {
                            "desk:files" => {
                                let _ = self.launch_app("files", Vec::new());
                            }
                            "desk:editor" => {
                                let _ = self.launch_app("editor", Vec::new());
                            }
                            "desk:terminal" => {
                                let _ = self.launch_app("terminal", Vec::new());
                            }
                            _ => {}
                        }
                    }
                    return Ok(());
                }
                if win == self.panel.id {
                    if let Some(id) = self.panel_hits.hit(lx, ly).map(|s| s.to_string()) {
                        if id == "panel:start" {
                            if self.launcher.is_some() {
                                self.close_launcher()?;
                            } else {
                                self.open_launcher()?;
                            }
                        } else if id == "panel:settings" {
                            self.open_settings()?;
                        } else if let Some(rest) = id.strip_prefix("panel:task:") {
                            if let Ok(num) = rest.parse::<i32>() {
                                let target = WindowId(num);
                                if self.focused == Some(target) {
                                    self.minimize_window(target)?;
                                } else {
                                    self.focus_window(target)?;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
                if self.launcher.as_ref().map(|w| w.id) == Some(win) {
                    if let Some(id) = self.launcher_hits.hit(lx, ly).map(|s| s.to_string()) {
                        if let Some(app_id) = id.strip_prefix("launcher:") {
                            let app_id = app_id.to_string();
                            self.close_launcher()?;
                            let _ = self.launch_app(&app_id, Vec::new());
                        }
                    } else {
                        self.close_launcher()?;
                    }
                    return Ok(());
                }
                if self.settings_dialog.as_ref().map(|w| w.id) == Some(win) {
                    if let Some(id) = self.settings_hits.hit(lx, ly).map(|s| s.to_string()) {
                        match id.as_str() {
                            "settings:theme:standard" => {
                                self.handle_actions(vec![AppAction::SetTheme("standard".into())], None);
                                self.dirty_settings = true;
                                self.render_dirty()?;
                            }
                            "settings:theme:dark" => {
                                self.handle_actions(vec![AppAction::SetTheme("dark".into())], None);
                                self.dirty_settings = true;
                                self.render_dirty()?;
                            }
                            "settings:wallpaper:default" => {
                                self.handle_actions(
                                    vec![AppAction::SetWallpaper(
                                        "/usr/system/wallpapers/starwars.jpg".into(),
                                    )],
                                    None,
                                );
                                self.dirty_settings = true;
                                self.render_dirty()?;
                            }
                            "settings:close" => self.close_settings()?,
                            _ => {}
                        }
                    }
                    return Ok(());
                }
                if let Some(pos) = self.apps.iter().position(|a| a.id == win) {
                    let hit = self.apps[pos].hits.hit(lx, ly).map(|s| s.to_string());
                    if self.focused != Some(win) {
                        self.focused = Some(win);
                        let _ = self.backend.activate_window(win);
                    }
                    let home = self.settings.home.clone();
                    let mut ctx = AppContext {
                        vfs: self.vfs.as_mut(),
                        home: &home,
                        args: &[],
                        actions: Vec::new(),
                    };
                    let event = AppEvent::PointerDown {
                        id: hit,
                        x: lx,
                        y: ly,
                        clicks,
                    };
                    let _ = self.apps[pos].app.on_event(&mut ctx, event);
                    let actions = ctx.actions;
                    self.apps[pos].dirty = true;
                    self.handle_actions(actions, Some(win));
                    self.render_dirty()?;
                }
                let _ = button;
                let _ = PointerButton::Left;
            }
            DeskEvent::PointerAxis { win, x, y, delta } => {
                if let Some(pos) = self.apps.iter().position(|a| a.id == win) {
                    let _ = (x, y);
                    let home = self.settings.home.clone();
                    let mut ctx = AppContext {
                        vfs: self.vfs.as_mut(),
                        home: &home,
                        args: &[],
                        actions: Vec::new(),
                    };
                    let _ = self.apps[pos].app.on_event(&mut ctx, AppEvent::Scroll { delta });
                    let actions = ctx.actions;
                    self.apps[pos].dirty = true;
                    self.handle_actions(actions, Some(win));
                    self.render_dirty()?;
                }
            }
            DeskEvent::TextInput { win, text } => {
                if let Some(pos) = self.apps.iter().position(|a| a.id == win) {
                    let home = self.settings.home.clone();
                    let mut ctx = AppContext {
                        vfs: self.vfs.as_mut(),
                        home: &home,
                        args: &[],
                        actions: Vec::new(),
                    };
                    let _ = self.apps[pos].app.on_event(&mut ctx, AppEvent::Text(text));
                    let actions = ctx.actions;
                    self.apps[pos].dirty = true;
                    self.handle_actions(actions, Some(win));
                    self.render_dirty()?;
                }
            }
            DeskEvent::KeyPress { win, key } => {
                let name = key_name(key.keycode);
                let ctrl = key.modifiers & (1 << 1) != 0;
                if name == "Escape" {
                    if self.launcher.is_some() {
                        self.close_launcher()?;
                    } else if self.settings_dialog.is_some() {
                        self.close_settings()?;
                    }
                    return Ok(());
                }
                if let Some(pos) = self.apps.iter().position(|a| a.id == win) {
                    let home = self.settings.home.clone();
                    let mut ctx = AppContext {
                        vfs: self.vfs.as_mut(),
                        home: &home,
                        args: &[],
                        actions: Vec::new(),
                    };
                    let _ = self.apps[pos]
                        .app
                        .on_event(&mut ctx, AppEvent::Key { key: name, ctrl });
                    let actions = ctx.actions;
                    self.apps[pos].dirty = true;
                    self.handle_actions(actions, Some(win));
                    self.render_dirty()?;
                }
            }
            DeskEvent::WinConfigure { win, x, y, w, h } => {
                if let Some(pos) = self.apps.iter().position(|a| a.id == win) {
                    let new_size = Size::new(w.max(1), h.max(1));
                    if new_size != self.apps[pos].size {
                        if let Ok(surface) = self.backend.create_surface(
                            new_size.width,
                            new_size.height,
                            SurfaceFlags { alpha: false, double_buffer: true },
                        ) {
                            if self.backend.set_window_surface(win, surface.as_ref()).is_ok() {
                                let old = std::mem::replace(&mut self.apps[pos].surface, surface);
                                let _ = self.backend.destroy_surface(old);
                                self.apps[pos].size = new_size;
                            }
                        }
                    }
                    self.apps[pos].geometry = Rect::new(x, y, w, h);
                    self.apps[pos].dirty = true;
                    self.render_dirty()?;
                }
            }
            DeskEvent::WinFocus { win, focused } => {
                if focused {
                    self.focused = Some(win);
                } else if self.focused == Some(win) {
                    self.focused = None;
                }
                self.dirty_panel = true;
                self.render_dirty()?;
            }
            DeskEvent::WinState { win, state } => {
                if let Some(app) = self.apps.iter_mut().find(|a| a.id == win) {
                    if state == WindowState::Minimized && self.focused == Some(win) {
                        self.focused = None;
                    }
                    app.dirty = true;
                }
                self.dirty_panel = true;
                self.render_dirty()?;
            }
            DeskEvent::WinClose { win } => {
                self.close_window(win)?;
            }
            DeskEvent::WinInfo | DeskEvent::FrameDone { .. } | DeskEvent::DisplayChanged | DeskEvent::ThemeChanged => {}
            _ => {}
        }
        Ok(())
    }

    pub fn tick(&mut self) -> Result<bool> {
        let ev = self.backend.wait_event(Duration::from_millis(16))?;
        let had = ev.is_some();
        if let Some(ev) = ev {
            self.handle_event(ev)?;
        }
        self.render_dirty()?;
        Ok(had)
    }

    pub fn run_forever(&mut self) -> Result<()> {
        loop {
            self.tick()?;
        }
    }
}

fn key_name(code: u32) -> String {
    match code {
        0x16 => "s".into(),
        0x11 => "n".into(),
        0x06 => "c".into(),
        0x28 => "Enter".into(),
        0x29 => "Escape".into(),
        0x2A => "Backspace".into(),
        0x2B => "Tab".into(),
        0x4C => "Delete".into(),
        0x4A => "Home".into(),
        0x4D => "End".into(),
        0x4F => "Right".into(),
        0x50 => "Left".into(),
        0x51 => "Down".into(),
        0x52 => "Up".into(),
        _ => format!("0x{code:x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use osjs_platform::MockBackend;
    use osjs_render::MockTextEngine;
    use osjs_ui::RecordingRenderer;
    use osjs_vfs::LocalVfs;

    fn click(session: &mut Session<MockBackend>, win: WindowId, rect: Rect, clicks: u8) {
        let g = if win == session.panel.id {
            session.panel.geometry
        } else if win == session.desktop.id {
            session.desktop.geometry
        } else if let Some(w) = session.launcher.as_ref().filter(|w| w.id == win) {
            w.geometry
        } else if let Some(w) = session.settings_dialog.as_ref().filter(|w| w.id == win) {
            w.geometry
        } else {
            session.apps.iter().find(|a| a.id == win).map(|a| a.geometry).unwrap_or_default()
        };
        session
            .handle_event(DeskEvent::PointerButton {
                win,
                x: g.x + rect.x + rect.w as i32 / 2,
                y: g.y + rect.y + rect.h as i32 / 2,
                button: PointerButton::Left,
                pressed: true,
                clicks,
            })
            .unwrap();
    }

    fn setup() -> (Session<MockBackend>, std::path::PathBuf) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!("osjs-shell-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let mut vfs = LocalVfs::new_host(&base);
        vfs.write("/home/root/hello.txt", b"hello").unwrap();
        let settings = Settings {
            wallpaper: "/nonexistent/wallpaper.jpg".into(),
            ..Settings::default()
        };
        let session = Session::new(
            MockBackend::default_display(),
            Box::new(vfs),
            settings,
            Theme::default(),
            Box::new(MockTextEngine::default()),
            Box::new(RecordingRenderer::default()),
        )
        .unwrap();
        (session, base)
    }

    #[test]
    fn boot_creates_desktop_and_panel() {
        let (session, base) = setup();
        assert_eq!(session.backend.wm_policy_desktop, true);
        assert_eq!(session.backend.theme.0, "macos");
        assert_eq!(session.desktop.geometry, Rect::new(0, 0, 1280, 800));
        assert_eq!(session.panel.geometry.h, 36);
        assert!(session.desktop_hits.region("desk:files").is_some());
        assert!(session.panel_hits.region("panel:start").is_some());
        assert!(session.panel_hits.region("panel:settings").is_some());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn launcher_and_taskbar_flow() {
        let (mut session, base) = setup();
        let panel = session.panel_id();
        let start = session.panel_hits.region("panel:start").unwrap();
        click(&mut session, panel, start, 1);
        assert!(session.launcher_id().is_some());
        let launcher = session.launcher_id().unwrap();
        let editor_item = session.launcher_hits.region("launcher:editor").unwrap();
        click(&mut session, launcher, editor_item, 1);
        assert!(session.launcher_id().is_none());
        assert_eq!(session.apps.len(), 1);
        let app_id = session.apps[0].id;
        assert!(session.panel_hits.region(&format!("panel:task:{}", app_id.0)).is_some());
        // Clicking the focused task minimizes it; clicking again restores/focuses.
        let task = session.panel_hits.region(&format!("panel:task:{}", app_id.0)).unwrap();
        click(&mut session, panel, task, 1);
        assert_eq!(session.focused, None);
        click(&mut session, panel, task, 1);
        assert_eq!(session.focused, Some(app_id));
        session.close_window(app_id).unwrap();
        assert!(session.apps.is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn files_double_click_opens_editor_and_save() {
        let (mut session, base) = setup();
        let files = session.launch_app("files", Vec::new()).unwrap();
        let row = session.apps.iter().find(|a| a.id == files).unwrap().hits.region("files#0").unwrap();
        click(&mut session, files, row, 2);
        assert_eq!(session.apps.len(), 2);
        assert_eq!(session.apps[1].title, "Text Editor");
        let editor = session.apps[1].id;
        session
            .handle_event(DeskEvent::TextInput { win: editor, text: " world".into() })
            .unwrap();
        session
            .handle_event(DeskEvent::KeyPress {
                win: editor,
                key: osjs_platform::KeyEvent { keycode: 0x16, modifiers: 1 << 1, repeat: 0 },
            })
            .unwrap();
        assert_eq!(session.vfs.read("/home/root/hello.txt").unwrap(), b"hello world");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn settings_switches_theme_and_persists() {
        let (mut session, base) = setup();
        let panel = session.panel_id();
        let settings_btn = session.panel_hits.region("panel:settings").unwrap();
        click(&mut session, panel, settings_btn, 1);
        let dialog = session.settings_id().unwrap();
        let dark = session.settings_hits.region("settings:theme:dark").unwrap();
        click(&mut session, dialog, dark, 1);
        assert_eq!(session.theme.name, "dark");
        assert!(session.vfs.exists("/home/root/.osjs/settings.json"));
        let close = session.settings_hits.region("settings:close").unwrap();
        click(&mut session, dialog, close, 1);
        assert!(session.settings_id().is_none());
        let _ = std::fs::remove_dir_all(&base);
    }
}
