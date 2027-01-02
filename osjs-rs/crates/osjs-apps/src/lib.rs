//! Built-in OS.js Rust applications: Files, Text Editor and Terminal.

pub mod editor;
pub mod files;
pub mod terminal;

use osjs_core::{Result, Size, Theme, Vfs};
use osjs_ui::{UiEvent, View};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppEvent {
    PointerDown { id: Option<String>, x: i32, y: i32, clicks: u8 },
    PointerUp { x: i32, y: i32 },
    PointerMove { x: i32, y: i32 },
    Scroll { delta: i32 },
    Key { key: String, ctrl: bool },
    Text(String),
    Resize { width: u32, height: u32 },
}

impl From<UiEvent> for AppEvent {
    fn from(ev: UiEvent) -> Self {
        match ev {
            UiEvent::PointerDown { x, y, clicks, .. } => AppEvent::PointerDown { id: None, x, y, clicks },
            UiEvent::PointerUp { x, y, .. } => AppEvent::PointerUp { x, y },
            UiEvent::PointerMove { x, y } => AppEvent::PointerMove { x, y },
            UiEvent::Scroll { delta, .. } => AppEvent::Scroll { delta },
            UiEvent::Key { key, ctrl } => AppEvent::Key { key, ctrl },
            UiEvent::Text(text) => AppEvent::Text(text),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppAction {
    Close,
    SetTitle(String),
    OpenEditor(String),
    OpenTerminal(String),
    SetTheme(String),
    SetWallpaper(String),
    Notify { title: String, body: String },
}

pub struct AppContext<'a> {
    pub vfs: &'a mut dyn Vfs,
    pub home: &'a str,
    pub args: &'a [String],
    pub actions: Vec<AppAction>,
}

pub trait App {
    fn id(&self) -> &str;
    fn init(&mut self, ctx: &mut AppContext) -> Result<()>;
    fn on_event(&mut self, ctx: &mut AppContext, event: AppEvent) -> Result<()>;
    fn view(&self, theme: &Theme, size: Size) -> View;
}

pub fn create(id: &str) -> Option<Box<dyn App>> {
    match id {
        "files" => Some(Box::new(files::FilesApp::default())),
        "editor" => Some(Box::new(editor::EditorApp::default())),
        "terminal" => Some(Box::new(terminal::TerminalApp::default())),
        _ => None,
    }
}

pub fn builtin_ids() -> &'static [&'static str] {
    &["files", "editor", "terminal"]
}

#[cfg(test)]
mod tests {
    use super::*;
    use osjs_core::{Size, Theme, Vfs};
    use osjs_vfs::LocalVfs;

    fn setup(tag: &str) -> (LocalVfs, std::path::PathBuf) {
        let base = std::env::temp_dir().join(format!("osjs-apps-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        (LocalVfs::new_host(&base), base)
    }

    fn ctx<'a>(vfs: &'a mut LocalVfs, home: &'a str, args: &'a [String]) -> AppContext<'a> {
        AppContext { vfs, home, args, actions: Vec::new() }
    }

    #[test]
    fn files_lists_and_opens_editor() {
        let (mut vfs, base) = setup("files");
        vfs.write("/home/root/hello.txt", b"hello").unwrap();
        vfs.mkdir("/home/root/sub").unwrap();
        let mut app = files::FilesApp::default();
        let home = "/home/root".to_string();
        let mut c = ctx(&mut vfs, &home, &[]);
        app.init(&mut c).unwrap();
        assert_eq!(app.entries.len(), 2);
        assert!(app.entries[0].is_dir());
        let file_idx = app.entries.iter().position(|e| e.name == "hello.txt").unwrap();
        let mut c = ctx(&mut vfs, &home, &[]);
        app.on_event(
            &mut c,
            AppEvent::PointerDown { id: Some(format!("files#{file_idx}")), x: 0, y: 0, clicks: 2 },
        )
        .unwrap();
        assert_eq!(c.actions, vec![AppAction::OpenEditor("/home/root/hello.txt".into())]);
        let view = app.view(&Theme::default(), Size::new(800, 500));
        assert!(matches!(view, View::Column { .. }));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn editor_opens_edits_and_saves() {
        let (mut vfs, base) = setup("editor");
        vfs.write("/home/root/a.txt", b"abc").unwrap();
        let mut app = editor::EditorApp::default();
        let home = "/home/root".to_string();
        let args = vec!["/home/root/a.txt".to_string()];
        let mut c = ctx(&mut vfs, &home, &args);
        app.init(&mut c).unwrap();
        assert_eq!(app.text, "abc");
        let mut c = ctx(&mut vfs, &home, &args);
        app.on_event(&mut c, AppEvent::Text("d".into())).unwrap();
        app.on_event(&mut c, AppEvent::Key { key: "s".into(), ctrl: true }).unwrap();
        let actions = std::mem::take(&mut c.actions);
        drop(c);
        assert_eq!(vfs.read("/home/root/a.txt").unwrap(), b"abcd");
        assert!(!app.dirty);
        assert!(actions.iter().any(|a| matches!(a, AppAction::Notify { .. })));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn terminal_commands_use_vfs() {
        let (mut vfs, base) = setup("term");
        vfs.write("/home/root/note.txt", b"hi").unwrap();
        let mut app = terminal::TerminalApp::default();
        let home = "/home/root".to_string();
        let args: Vec<String> = Vec::new();
        let mut c = ctx(&mut vfs, &home, &args);
        app.init(&mut c).unwrap();
        for cmd in ["pwd", "ls", "mkdir demo", "cd demo", "pwd", "cd ..", "cat note.txt", "rm demo"] {
            let mut c = ctx(&mut vfs, &home, &args);
            app.on_event(&mut c, AppEvent::Text(cmd.into())).unwrap();
            app.on_event(&mut c, AppEvent::Key { key: "Enter".into(), ctrl: false }).unwrap();
        }
        let out = app.lines.join("\n");
        assert!(out.contains("/home/root"));
        assert!(out.contains("note.txt"));
        assert!(out.contains("hi"));
        assert!(!vfs.exists("/home/root/demo"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
