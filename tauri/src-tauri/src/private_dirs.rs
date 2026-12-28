//! Keep the folders that hold logs readable only by the user they belong to.
//!
//! The log plugin and the crash log create their folders and files with the
//! default umask, usually readable by everyone. Closing the folders also covers
//! rotated files and files written by earlier versions.

use tauri::Manager;

/// Restrict the app's log folder and its config folder, which holds
/// `crash-log.jsonl`, to their owner. Logs a warning on failure, since that is
/// no reason not to start.
pub(crate) fn make_private<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    for dir in [app.path().app_log_dir(), app.path().app_config_dir()] {
        let result = dir
            .map_err(|e| e.to_string())
            .and_then(|dir| restrict(&dir).map_err(|e| format!("{}: {}", dir.display(), e)));
        if let Err(e) = result {
            log::warn!("Failed to make a folder private: {}", e);
        }
    }
}

/// Creates the folder if needed, so that nothing creates it open later.
#[cfg(unix)]
fn restrict(dir: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir)?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}

/// Windows keeps these folders in the user's profile, which is already private.
#[cfg(not(unix))]
fn restrict(_dir: &std::path::Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let name = format!("gptme-private-dirs-{}-{}", tag, std::process::id());
        std::env::temp_dir().join(name)
    }

    fn mode(dir: &std::path::Path) -> u32 {
        std::fs::metadata(dir).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn restrict_closes_an_existing_folder_to_other_users() {
        let dir = temp_dir("existing");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        restrict(&dir).unwrap();

        assert_eq!(mode(&dir), 0o700);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn restrict_creates_a_missing_folder_closed() {
        let dir = temp_dir("missing");

        restrict(&dir).unwrap();

        assert_eq!(mode(&dir), 0o700);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
