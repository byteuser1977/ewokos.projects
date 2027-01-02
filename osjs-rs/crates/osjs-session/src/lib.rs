//! `/bin/osjs-session` entry point and EwokOS session bootstrap.

use osjs_core::Result;
use osjs_shell::Session;
use std::ffi::{c_char, CStr};

#[cfg(target_arch = "aarch64")]
pub fn run_ewokos(probe: bool) -> Result<()> {
    use osjs_core::{Settings, Theme};
    use osjs_ewokos::{DuiRenderer, DuiTextEngine, EwokBackend};
    use osjs_packages::{builtin_registry, load_from_dirs};
    use osjs_vfs::LocalVfs;
    use std::path::Path;

    let mut backend = EwokBackend::connect("/dev/desk")?;
    if probe {
        let display = backend.display_info()?;
        log(&format!(
            "osjs: probe display {}x{} scale={} refresh={}",
            display.width, display.height, display.scale, display.refresh_hz
        ));
        return Ok(());
    }

    let mut settings = Settings::load(Path::new("/etc/osjs.json"));
    let user_path = format!("{}/.osjs/settings.json", settings.home.trim_end_matches('/'));
    if let Ok(user) = std::fs::read_to_string(&user_path) {
        let _ = settings.merge_json(&user);
    }
    let theme = {
        let mut t = Theme::load(Path::new("/etc/osjs/themes/standard.json"));
        if settings.theme == "dark" {
            t = Theme::dark();
        }
        t
    };
    let vfs = Box::new(LocalVfs::ewokos());
    let mut registry = builtin_registry();
    if let Ok(scanned) = load_from_dirs(vfs.as_ref(), &settings.apps_dirs) {
        for m in scanned.list() {
            registry.register(m.clone());
        }
    }
    let text = Box::new(DuiTextEngine::default());
    let renderer = Box::new(DuiRenderer::default());
    let mut session = Session::new(backend, vfs, settings, theme, text, renderer)?
        .with_registry(registry);
    log("osjs: session started");
    session.run_forever()
}

#[cfg(not(target_arch = "aarch64"))]
pub fn run_ewokos(_probe: bool) -> Result<()> {
    Err(osjs_core::OsjsError::Backend(
        "EwokOS session is only available on the aarch64 target; use --demo on the host".into(),
    ))
}

fn log(msg: &str) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::ffi::CString;
        if let Ok(c) = CString::new(msg) {
            unsafe { osjs_ewokos::ffi::osjs_klog(c.as_ptr()) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eprintln!("{msg}");
    }
}

pub fn host_demo() -> Result<()> {
    use osjs_core::{Settings, Theme};
    use osjs_platform::MockBackend;
    use osjs_render::MockTextEngine;
    use osjs_ui::RecordingRenderer;
    use osjs_vfs::LocalVfs;

    let base = std::env::temp_dir().join(format!("osjs-demo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base)?;
    let mut settings = Settings::default();
    settings.wallpaper = "/nonexistent/wallpaper.jpg".into();
    let vfs = LocalVfs::new_host(&base);
    let backend = MockBackend::default_display();
    let mut session = Session::new(
        backend,
        Box::new(vfs),
        settings,
        Theme::default(),
        Box::new(MockTextEngine::default()),
        Box::new(RecordingRenderer::default()),
    )?;
    let files = session.launch_app("files", Vec::new())?;
    let terminal = session.launch_app("terminal", Vec::new())?;
    let editor = session.launch_app("editor", Vec::new())?;
    println!(
        "osjs demo: desktop={} panel={} files={:?} terminal={:?} editor={:?}",
        session.desktop_id().0,
        session.panel_id().0,
        files,
        terminal,
        editor
    );
    for (id, title) in session.app_windows() {
        println!("  window {}: {}", id.0, title);
    }
    let _ = std::fs::remove_dir_all(&base);
    Ok(())
}

#[no_mangle]
pub extern "C" fn osjs_session_main(argc: i32, argv: *const *const c_char) -> i32 {
    let mut probe = false;
    if !argv.is_null() && argc > 1 {
        for i in 1..argc as usize {
            let p = unsafe { *argv.add(i) };
            if p.is_null() {
                continue;
            }
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy();
            if s == "--probe" {
                probe = true;
            }
        }
    }
    match run_ewokos(probe) {
        Ok(()) => 0,
        Err(e) => {
            log(&format!("osjs: fatal: {e}"));
            1
        }
    }
}
