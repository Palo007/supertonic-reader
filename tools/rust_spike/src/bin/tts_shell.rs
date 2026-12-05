//! The desktop shell a Rust rewrite would need, and nothing else: one WebView2
//! window showing the current UI, a tray icon, and the global hotkeys. Used
//! only to measure idle memory against Neutralino + the Python hotkey process.
//!
//!     shell [url]      (default http://127.0.0.1:7860/)

use global_hotkey::{
    hotkey::{Code, HotKey, Modifiers},
    GlobalHotKeyEvent, GlobalHotKeyManager,
};
use tao::{
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::WindowBuilder,
};
use tray_icon::{menu::{Menu, MenuItem, PredefinedMenuItem}, Icon, TrayIconBuilder};
use wry::{WebViewBuilder, WebViewBuilderExtWindows};

fn main() {
    eprintln!("stage: start");
    let url = std::env::args().nth(1).unwrap_or_else(|| "http://127.0.0.1:7860/".into());
    let event_loop = EventLoopBuilder::new().build();
    eprintln!("stage: event loop");
    let window = WindowBuilder::new()
        .with_title("Supertonic TTS (Rust shell spike)")
        .with_inner_size(tao::dpi::LogicalSize::new(1100.0, 800.0))
        .build(&event_loop)
        .unwrap();
    // Same WebView2 flags as the Neutralino window, so the comparison is fair.
    eprintln!("stage: window");
    let mut wb = WebViewBuilder::new().with_url(&url);
    if std::env::var("SPIKE_NO_ARGS").is_err() {
        wb = wb.with_additional_browser_args("--disable-gpu --single-process");
    }
    let _webview = if std::env::var("SPIKE_NO_WEBVIEW").is_err() { Some(wb.build(&window).unwrap()) } else { None };
    eprintln!("stage: webview");

    let menu = Menu::new();
    let open = MenuItem::new("Open", true, None);
    let quit = MenuItem::new("Quit", true, None);
    menu.append_items(&[&open, &PredefinedMenuItem::separator(), &quit]).unwrap();
    let rgba = vec![0x3bu8, 0x5b, 0xfd, 0xff].repeat(32 * 32);
    eprintln!("stage: menu");
    let _tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("Supertonic TTS")
        .with_icon(Icon::from_rgba(rgba, 32, 32).unwrap())
        .build()
        .unwrap();

    eprintln!("stage: tray");
    let hk = GlobalHotKeyManager::new().unwrap();
    let m = Modifiers::CONTROL | Modifiers::ALT;
    // Shift added so the spike never steals the running app's real hotkeys.
    for code in [Code::KeyS, Code::KeyP, Code::KeyX, Code::KeyA] {
        hk.register(HotKey::new(Some(m | Modifiers::SHIFT), code)).unwrap();
    }

    eprintln!("stage: hotkeys");
    let quit_id = quit.id().clone();
    event_loop.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        if let Ok(e) = GlobalHotKeyEvent::receiver().try_recv() {
            println!("hotkey {:?}", e.id);
        }
        if let Ok(e) = tray_icon::menu::MenuEvent::receiver().try_recv() {
            if e.id == quit_id {
                *flow = ControlFlow::Exit;
            }
        }
        if let Event::WindowEvent { event: WindowEvent::CloseRequested, .. } = event {
            *flow = ControlFlow::Exit;
        }
    });
}
