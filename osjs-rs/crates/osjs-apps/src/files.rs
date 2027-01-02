use crate::{App, AppAction, AppContext, AppEvent};
use osjs_core::{FileKind, Result, Size, Theme, VfsEntry};
use osjs_ui::{ListItem, Style, View};

pub struct FilesApp {
    pub path: String,
    pub entries: Vec<VfsEntry>,
    pub selected: Option<usize>,
    pub error: Option<String>,
}

impl Default for FilesApp {
    fn default() -> Self {
        Self { path: String::new(), entries: Vec::new(), selected: None, error: None }
    }
}

impl FilesApp {
    fn load(&mut self, ctx: &mut AppContext) {
        match ctx.vfs.read_dir(&self.path) {
            Ok(entries) => {
                self.entries = entries;
                self.error = None;
                if let Some(i) = self.selected {
                    if i >= self.entries.len() {
                        self.selected = None;
                    }
                }
            }
            Err(e) => {
                self.entries.clear();
                self.error = Some(format!("Cannot read {}: {e}", self.path));
            }
        }
    }

    fn navigate(&mut self, ctx: &mut AppContext, path: &str) {
        let normalized = normalize(&self.path, path);
        let old = self.path.clone();
        self.path = normalized;
        self.selected = None;
        self.load(ctx);
        if self.error.is_some() {
            self.path = old;
            self.load(ctx);
        }
    }

    fn open_entry(&mut self, ctx: &mut AppContext, index: usize) {
        let Some(entry) = self.entries.get(index).cloned() else { return };
        if entry.kind == FileKind::Directory {
            self.navigate(ctx, &entry.path);
        } else if is_text(&entry.name) {
            ctx.actions.push(AppAction::OpenEditor(entry.path));
        } else {
            ctx.actions.push(AppAction::Notify {
                title: "Files".into(),
                body: format!("No viewer for {}", entry.name),
            });
        }
    }
}

fn is_text(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const EXT: &[&str] = &[
        ".txt", ".md", ".json", ".toml", ".rs", ".c", ".h", ".cc", ".hpp", ".py", ".sh", ".js", ".ts",
        ".css", ".html", ".xml", ".conf", ".cfg", ".log", ".csv",
    ];
    EXT.iter().any(|e| lower.ends_with(e))
}

fn normalize(cwd: &str, arg: &str) -> String {
    let joined = if arg.starts_with('/') {
        arg.to_string()
    } else if arg == "." || arg.is_empty() {
        cwd.to_string()
    } else if arg == ".." {
        parent(cwd)
    } else {
        format!("{}/{}", cwd.trim_end_matches('/'), arg)
    };
    let mut parts: Vec<&str> = Vec::new();
    for p in joined.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            x => parts.push(x),
        }
    }
    format!("/{}", parts.join("/"))
}

fn parent(path: &str) -> String {
    let p = path.trim_end_matches('/');
    match p.rfind('/') {
        Some(0) | None => "/".into(),
        Some(i) => p[..i].to_string(),
    }
}

impl App for FilesApp {
    fn id(&self) -> &str {
        "files"
    }

    fn init(&mut self, ctx: &mut AppContext) -> Result<()> {
        self.path = ctx
            .args
            .first()
            .cloned()
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| ctx.home.to_string());
        self.load(ctx);
        Ok(())
    }

    fn on_event(&mut self, ctx: &mut AppContext, event: AppEvent) -> Result<()> {
        match event {
            AppEvent::PointerDown { id: Some(id), clicks, .. } => {
                if let Some(rest) = id.strip_prefix("files#") {
                    if let Ok(i) = rest.parse::<usize>() {
                        self.selected = Some(i);
                        if clicks >= 2 {
                            self.open_entry(ctx, i);
                        }
                    }
                    return Ok(());
                }
                match id.as_str() {
                    "files:up" => {
                        let p = parent(&self.path);
                        self.navigate(ctx, &p);
                    }
                    "files:refresh" => self.load(ctx),
                    "files:home" => self.navigate(ctx, ctx.home),
                    "files:usr" => self.navigate(ctx, "/usr"),
                    "files:apps" => self.navigate(ctx, "/apps"),
                    "files:tmp" => self.navigate(ctx, "/tmp"),
                    "files:newdir" => {
                        let mut n = 1;
                        let mut path = format!("{}/New Folder", self.path.trim_end_matches('/'));
                        while ctx.vfs.exists(&path) {
                            path = format!("{}/New Folder {}", self.path.trim_end_matches('/'), n);
                            n += 1;
                        }
                        if let Err(e) = ctx.vfs.mkdir(&path) {
                            self.error = Some(format!("mkdir failed: {e}"));
                        } else {
                            self.load(ctx);
                        }
                    }
                    "files:terminal" => {
                        ctx.actions.push(AppAction::OpenTerminal(self.path.clone()));
                    }
                    "files:open" => {
                        if let Some(i) = self.selected {
                            self.open_entry(ctx, i);
                        }
                    }
                    _ => {}
                }
            }
            AppEvent::Key { key, .. } if key == "Enter" => {
                if let Some(i) = self.selected {
                    self.open_entry(ctx, i);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn view(&self, theme: &Theme, _size: Size) -> View {
        let toolbar = View::row(vec![
            View::button("files:up", "Up"),
            View::button("files:refresh", "Refresh"),
            View::button("files:newdir", "New Folder"),
            View::button("files:terminal", "Terminal Here"),
            View::text(self.path.clone()).with_style(Style::new().grow().pad_xy(8, 6)),
        ])
        .with_style(Style::new().gap(6).pad(6).bg(theme.surface_alt));

        let sidebar = View::column(vec![
            View::button("files:home", "Home"),
            View::button("files:usr", "/usr"),
            View::button("files:apps", "/apps"),
            View::button("files:tmp", "/tmp"),
        ])
        .with_style(Style::new().gap(6).pad(6).width(140).bg(theme.surface_alt));

        let items: Vec<ListItem> = self
            .entries
            .iter()
            .map(|e| {
                let icon = if e.is_dir() { "D" } else { "F" };
                let sub = if e.is_dir() { "Directory".to_string() } else { format!("{} bytes", e.size) };
                ListItem::new(e.name.clone()).subtitle(sub).icon(icon)
            })
            .collect();
        let list = View::List {
            id: "files".into(),
            items,
            selected: self.selected,
            style: Style::new().grow().pad(4),
            row_height: 34,
        };
        let body = View::row(vec![sidebar, list]).with_style(Style::new().grow());

        let mut children = vec![toolbar, body];
        if let Some(err) = &self.error {
            children.push(View::text(err.clone()).with_style(Style::new().pad(6).bg(theme.surface_alt)));
        }
        View::column(children).with_style(Style::new().bg(theme.window_bg))
    }
}
