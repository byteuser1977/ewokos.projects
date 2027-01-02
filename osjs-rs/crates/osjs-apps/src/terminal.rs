use crate::{App, AppAction, AppContext, AppEvent};
use osjs_core::{Result, Size, Theme};
use osjs_ui::{Style, View};

pub struct TerminalApp {
    pub cwd: String,
    pub lines: Vec<String>,
    pub input: String,
    history: Vec<String>,
    history_idx: Option<usize>,
}

impl Default for TerminalApp {
    fn default() -> Self {
        Self {
            cwd: String::new(),
            lines: Vec::new(),
            input: String::new(),
            history: Vec::new(),
            history_idx: None,
        }
    }
}

fn resolve(cwd: &str, arg: &str) -> String {
    let joined = if arg.starts_with('/') {
        arg.to_string()
    } else if arg == "." || arg.is_empty() {
        cwd.to_string()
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

impl TerminalApp {
    fn execute(&mut self, ctx: &mut AppContext) {
        let cmd = self.input.trim().to_string();
        self.input.clear();
        self.lines.push(format!("{} $ {}", self.cwd, cmd));
        if cmd.is_empty() {
            return;
        }
        self.history.push(cmd.clone());
        self.history_idx = None;
        let words: Vec<&str> = cmd.split_whitespace().collect();
        let name = words[0];
        let arg = words.get(1).copied().unwrap_or("");
        match name {
            "help" => self.lines.push(
                "Commands: help pwd ls cd cat echo mkdir rm clear date whoami".into(),
            ),
            "pwd" => self.lines.push(self.cwd.clone()),
            "whoami" => self.lines.push("root".into()),
            "echo" => self.lines.push(cmd[4..].trim_start().to_string()),
            "date" => {
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                self.lines.push(format!("unix time: {secs}"));
            }
            "clear" => self.lines.clear(),
            "ls" => {
                let target = resolve(&self.cwd, arg);
                match ctx.vfs.read_dir(&target) {
                    Ok(entries) => {
                        for e in entries {
                            let suffix = if e.is_dir() { "/" } else { "" };
                            self.lines.push(format!("{}{}", e.name, suffix));
                        }
                    }
                    Err(e) => self.lines.push(format!("ls: {e}")),
                }
            }
            "cd" => {
                let target = resolve(&self.cwd, if arg.is_empty() { ctx.home } else { arg });
                match ctx.vfs.stat(&target) {
                    Ok(entry) if entry.is_dir() => self.cwd = target,
                    Ok(_) => self.lines.push(format!("cd: not a directory: {target}")),
                    Err(e) => self.lines.push(format!("cd: {e}")),
                }
            }
            "cat" => {
                if arg.is_empty() {
                    self.lines.push("cat: missing file".into());
                } else {
                    let target = resolve(&self.cwd, arg);
                    match ctx.vfs.read(&target) {
                        Ok(bytes) => self.lines.push(String::from_utf8_lossy(&bytes).to_string()),
                        Err(e) => self.lines.push(format!("cat: {e}")),
                    }
                }
            }
            "mkdir" => {
                if arg.is_empty() {
                    self.lines.push("mkdir: missing directory".into());
                } else {
                    let target = resolve(&self.cwd, arg);
                    if let Err(e) = ctx.vfs.mkdir(&target) {
                        self.lines.push(format!("mkdir: {e}"));
                    }
                }
            }
            "rm" => {
                if arg.is_empty() {
                    self.lines.push("rm: missing path".into());
                } else {
                    let target = resolve(&self.cwd, arg);
                    if let Err(e) = ctx.vfs.remove(&target) {
                        self.lines.push(format!("rm: {e}"));
                    }
                }
            }
            "open" => {
                if arg.is_empty() {
                    self.lines.push("open: missing app".into());
                } else {
                    match arg {
                        "files" => ctx.actions.push(AppAction::OpenTerminal(self.cwd.clone())),
                        _ => self.lines.push(format!("open: unknown app {arg}")),
                    }
                }
            }
            _ => self.lines.push(format!("{name}: command not found")),
        }
    }
}

impl App for TerminalApp {
    fn id(&self) -> &str {
        "terminal"
    }

    fn init(&mut self, ctx: &mut AppContext) -> Result<()> {
        self.cwd = ctx
            .args
            .first()
            .cloned()
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| ctx.home.to_string());
        if self.lines.is_empty() {
            self.lines.push("OS.js Terminal - type 'help'".into());
        }
        Ok(())
    }

    fn on_event(&mut self, ctx: &mut AppContext, event: AppEvent) -> Result<()> {
        match event {
            AppEvent::Text(s) => self.input.push_str(&s),
            AppEvent::Key { key, ctrl } => {
                if ctrl && key.eq_ignore_ascii_case("c") {
                    self.input.clear();
                } else if key == "Backspace" {
                    self.input.pop();
                } else if key == "Enter" {
                    self.execute(ctx);
                } else if key == "Up" {
                    if !self.history.is_empty() {
                        let idx = match self.history_idx {
                            None => self.history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        self.history_idx = Some(idx);
                        self.input = self.history[idx].clone();
                    }
                } else if key == "Down" {
                    if let Some(i) = self.history_idx {
                        if i + 1 < self.history.len() {
                            self.history_idx = Some(i + 1);
                            self.input = self.history[i + 1].clone();
                        } else {
                            self.history_idx = None;
                            self.input.clear();
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn view(&self, theme: &Theme, _size: Size) -> View {
        let output = self.lines.join("\n");
        let line_h = theme.font_size + 4;
        let total_h = (self.lines.len() as u32).max(1) * line_h;
        let viewport_h = 260u32;
        let offset = total_h.saturating_sub(viewport_h) as i32;
        let scroll = View::Scroll {
            id: "terminal:scroll".into(),
            child: Box::new(
                View::text(output)
                    .with_style(Style::new().pad(8).bg(theme.window_bg)),
            ),
            style: Style::new().grow().height(viewport_h),
            offset,
        };
        let input = View::TextInput {
            id: "terminal:input".into(),
            value: self.input.clone(),
            placeholder: "Type a command...".into(),
            style: Style::new().grow().height(32).pad(4),
            focused: true,
            multiline: false,
        };
        View::column(vec![
            View::text(self.cwd.clone()).with_style(Style::new().pad_xy(8, 4).bg(theme.surface_alt)),
            scroll,
            input,
        ])
        .with_style(Style::new().bg(theme.window_bg))
    }
}
