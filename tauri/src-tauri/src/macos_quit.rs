//! The Quit item of the macOS menu bar.

use tauri::{menu::MenuItem, Manager};

/// Cmd+Q and "Quit gptme" in the menu bar end the process without a
/// `CloseRequested`, so the question about running work would never be asked.
/// Replace the default item by one that closes the window. Quit in the Dock
/// still ends the app directly: tao has no hook for it.
pub(crate) fn quit_by_closing_the_window(app: &tauri::AppHandle) -> tauri::Result<()> {
    let Some(menu) = app.menu() else {
        return Ok(());
    };
    for item in menu.items()? {
        let Some(submenu) = item.as_submenu() else {
            continue;
        };
        for (position, entry) in submenu.items()?.iter().enumerate() {
            let Some(predefined) = entry.as_predefined_menuitem() else {
                continue;
            };
            let text = predefined.text()?;
            if !text.replace('&', "").starts_with("Quit") {
                continue;
            }
            let quit = MenuItem::with_id(app, "quit", text, true, Some("Cmd+Q"))?;
            submenu.remove_at(position)?;
            submenu.insert(&quit, position)?;
            app.on_menu_event(|app, event| {
                if event.id() != "quit" {
                    return;
                }
                match app.get_webview_window("main") {
                    Some(window) => {
                        let _ = window.close();
                    }
                    None => app.exit(0),
                }
            });
            return Ok(());
        }
    }
    log::warn!("No Quit item in the menu; Cmd+Q does not ask about running work");
    Ok(())
}
