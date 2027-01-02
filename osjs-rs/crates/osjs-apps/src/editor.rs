use crate::{App, AppAction, AppContext, AppEvent};
use osjs_core::{Result, Size, Theme};
use osjs_ui::{Style, View};

pub struct EditorApp {
    pub path: Option<String>,
    pub text: String,
    pub dirty: bool,
    pub error: Option<String>,
}

impl Default for EditorApp {
    fn default() -> Self {
        Self { path: None, text: String::new(), dirty: false, error: None }
    }
}

impl EditorApp {
    fn save(&mut self, ctx: &mut AppContext) {
        let path = self
            .path
            .clone()
            .unwrap_or_else(|| format!("{}/untitled.txt", ctx.home.trim_end_matches('/')));
        match ctx.vfs.write(&path, self.text.as_bytes()) {
            Ok(()) => {
                self.path = Some(path.clone());
                self.dirty = false;
                self.error = None;
                ctx.actions.push(AppAction::SetTitle(format!("Editor - {path}")));
                ctx.actions.push(AppAction::Notify {
                    title: "Saved".into(),
                    body: path,
                });
            }
            Err(e) => self.error = Some(format!("Save failed: {e}")),
        }
    }

    fn open_path(&mut self, ctx: &mut AppContext, path: &str) {
        match ctx.vfs.read(path) {
            Ok(bytes) => {
                self.text = String::from_utf8_lossy(&bytes).to_string();
                self.path = Some(path.to_string());
                self.dirty = false;
                self.error = None;
            }
            Err(e) => self.error = Some(format!("Open failed: {e}")),
        }
    }
}

impl App for EditorApp {
    fn id(&self) -> &str {
        "editor"
    }

    fn init(&mut self, ctx: &mut AppContext) -> Result<()> {
        if let Some(path) = ctx.args.first() {
            self.open_path(ctx, path);
        }
        Ok(())
    }

    fn on_event(&mut self, ctx: &mut AppContext, event: AppEvent) -> Result<()> {
        match event {
            AppEvent::PointerDown { id: Some(id), .. } => match id.as_str() {
                "editor:save" => self.save(ctx),
                "editor:new" => {
                    self.path = None;
                    self.text.clear();
                    self.dirty = false;
                    self.error = None;
                }
                _ => {}
            },
            AppEvent::Text(s) => {
                self.text.push_str(&s);
                self.dirty = true;
            }
            AppEvent::Key { key, ctrl } => {
                if ctrl && key.eq_ignore_ascii_case("s") {
                    self.save(ctx);
                } else if ctrl && key.eq_ignore_ascii_case("n") {
                    self.path = None;
                    self.text.clear();
                    self.dirty = false;
                } else if key == "Backspace" {
                    self.text.pop();
                    self.dirty = true;
                } else if key == "Enter" {
                    self.text.push('\n');
                    self.dirty = true;
                } else if key == "Tab" {
                    self.text.push_str("    ");
                    self.dirty = true;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn view(&self, theme: &Theme, _size: Size) -> View {
        let title = self.path.clone().unwrap_or_else(|| "Untitled".into());
        let toolbar = View::row(vec![
            View::button("editor:save", "Save"),
            View::button("editor:new", "New"),
            View::text(title).with_style(Style::new().grow().pad_xy(8, 6)),
        ])
        .with_style(Style::new().gap(6).pad(6).bg(theme.surface_alt));

        let input = View::TextInput {
            id: "editor:input".into(),
            value: self.text.clone(),
            placeholder: "Start typing...".into(),
            style: Style::new().grow().height(320).pad(4),
            focused: true,
            multiline: true,
        };
        let status = if let Some(err) = &self.error {
            format!("{err}")
        } else if self.dirty {
            "Modified".into()
        } else {
            "Ready".into()
        };
        View::column(vec![
            toolbar,
            input,
            View::text(status).with_style(Style::new().pad_xy(8, 4).bg(theme.surface_alt)),
        ])
        .with_style(Style::new().bg(theme.window_bg))
    }
}
