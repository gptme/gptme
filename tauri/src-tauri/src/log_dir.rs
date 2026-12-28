//! Keep the log folder readable only by the user it belongs to.
//!
//! The log plugin creates the folder and its files with the default umask,
//! usually readable by everyone. Closing the folder also covers rotated files.

use tauri::Manager;

/// Restrict the app's log folder to its owner. Logs a warning on failure, since
/// a missing or odd log folder is no reason not to start.
pub(crate) fn make_private<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    let result = app
        .path()
        .app_log_dir()
        .map_err(|e| e.to_string())
        .and_then(|dir| restrict(&dir).map_err(|e| e.to_string()));
    if let Err(e) = result {
        log::warn!("Failed to make the log folder private: {}", e);
    }
}

#[cfg(unix)]
fn restrict(dir: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}

/// Windows keeps the folder in the user's profile, which is already private.
#[cfg(not(unix))]
fn restrict(_dir: &std::path::Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn restrict_closes_an_existing_folder_to_other_users() {
        let dir = std::env::temp_dir().join(format!("gptme-log-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let result = restrict(&dir);
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        std::fs::remove_dir_all(&dir).unwrap();

        result.unwrap();
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn restrict_reports_a_missing_folder() {
        assert!(restrict(std::path::Path::new("/nonexistent/gptme-logs")).is_err());
    }
}
