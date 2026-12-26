//! Clean up stale PyInstaller `_MEI*` temporary directories left behind by
//! previous `gptme-server` sidecar runs (e.g. after a crash or forced kill).

use std::path::Path;

/// Returns true if `dir` looks like a PyInstaller extraction directory
/// belonging to `gptme-server` rather than another PyInstaller application.
pub(crate) fn is_gptme_mei_dir(dir: &Path) -> bool {
    let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if !name.starts_with("_MEI") || !dir.is_dir() {
        return false;
    }
    dir.join("gptme").exists() || dir.join("gptme_server").exists()
}

/// Best-effort check for whether any running process still references `dir`.
/// On Linux we inspect `/proc/<pid>/exe` and `/proc/<pid>/maps`. On other
/// platforms we return `false` (on Windows, open files in an active `_MEI*`
/// directory prevent `remove_dir_all` from deleting it anyway).
#[cfg(target_os = "linux")]
pub(crate) fn is_mei_dir_in_use(dir: &Path) -> bool {
    let dir_str = dir.to_string_lossy();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else {
            continue;
        };
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let proc_dir = entry.path();
        if let Ok(exe) = std::fs::read_link(proc_dir.join("exe")) {
            if exe.to_string_lossy().contains(dir_str.as_ref()) {
                return true;
            }
        }
        if let Ok(maps) = std::fs::read_to_string(proc_dir.join("maps")) {
            if maps.contains(dir_str.as_ref()) {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn is_mei_dir_in_use(_dir: &Path) -> bool {
    false
}

/// Remove stale gptme `_MEI*` directories under `temp_dir`, skipping any
/// directory for which `in_use` returns `true`. Returns the number removed.
pub(crate) fn cleanup_stale_mei_dirs_in(temp_dir: &Path, in_use: impl Fn(&Path) -> bool) -> usize {
    let Ok(entries) = std::fs::read_dir(temp_dir) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if !is_gptme_mei_dir(&path) {
            continue;
        }
        if in_use(&path) {
            log::debug!("Skipping active gptme _MEI dir: {}", path.display());
            continue;
        }
        match std::fs::remove_dir_all(&path) {
            Ok(()) => {
                log::info!("Removed stale gptme _MEI dir: {}", path.display());
                removed += 1;
            }
            Err(e) => {
                log::debug!(
                    "Could not remove stale _MEI dir {} (may still be in use): {}",
                    path.display(),
                    e
                );
            }
        }
    }
    removed
}

/// Clean up stale gptme `_MEI*` directories in the system temp directory.
pub(crate) fn cleanup_stale_mei_dirs() -> usize {
    cleanup_stale_mei_dirs_in(&std::env::temp_dir(), is_mei_dir_in_use)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn removes_only_stale_gptme_mei_dirs() {
        let base =
            std::env::temp_dir().join(format!("gptme-mei-cleanup-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let stale_gptme = base.join("_MEI111111");
        fs::create_dir_all(stale_gptme.join("gptme")).unwrap();

        let active_gptme = base.join("_MEI222222");
        fs::create_dir_all(active_gptme.join("gptme")).unwrap();

        let other_app = base.join("_MEI333333");
        fs::create_dir_all(other_app.join("other_pkg")).unwrap();

        let unrelated = base.join("not_mei");
        fs::create_dir_all(unrelated.join("gptme")).unwrap();

        let removed = cleanup_stale_mei_dirs_in(&base, |p| p == active_gptme);
        assert_eq!(removed, 1);
        assert!(!stale_gptme.exists());
        assert!(active_gptme.exists());
        assert!(other_app.exists());
        assert!(unrelated.exists());

        let _ = fs::remove_dir_all(&base);
    }
}
