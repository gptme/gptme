//! Clean up stale PyInstaller `_MEI*` temporary directories left behind by
//! previous `gptme-server` sidecar runs (e.g. after a crash or forced kill).

use std::path::{Path, PathBuf};
use std::time::Duration;

/// A server that somebody else started a moment ago may still be unpacking.
const MIN_AGE: Duration = Duration::from_secs(60);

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

/// Whether any running process still uses `dir`. When this can't be told, the
/// answer is yes: a leftover folder costs disk space, a deleted one in use
/// breaks a running server.
#[cfg(target_os = "linux")]
pub(crate) fn is_mei_dir_in_use(dir: &Path) -> bool {
    let dir_str = dir.to_string_lossy();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return true;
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

#[cfg(target_os = "macos")]
pub(crate) fn is_mei_dir_in_use(dir: &Path) -> bool {
    // lsof prints the ids of processes with a file below `dir` open or mapped.
    // It exits with 1 both for "none" and for errors; only errors say so.
    // -w: without warnings, which would look like an error here.
    match std::process::Command::new("/usr/sbin/lsof")
        .args(["-w", "-t", "+D"])
        .arg(dir)
        .output()
    {
        Ok(out) => !out.stdout.is_empty() || !out.stderr.is_empty(),
        Err(_) => true,
    }
}

#[cfg(windows)]
pub(crate) fn is_mei_dir_in_use(dir: &Path) -> bool {
    // Windows refuses to open a loaded DLL for writing, and a running server
    // has the Python DLL at the top of its folder loaded.
    let Ok(entries) = std::fs::read_dir(dir) else {
        return true;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.extension().is_some_and(|ext| ext == "dll")
            && std::fs::OpenOptions::new().write(true).open(&path).is_err()
    })
}

/// The gptme `_MEI*` folders in the system temp directory. Call this before
/// this app starts its own server, so that the new server's folder, which no
/// process uses yet while it is being unpacked, is never in the list.
pub(crate) fn find_mei_dirs() -> Vec<PathBuf> {
    find_mei_dirs_in(&std::env::temp_dir(), MIN_AGE)
}

fn find_mei_dirs_in(temp_dir: &Path, min_age: Duration) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(temp_dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| is_gptme_mei_dir(path) && is_older_than(path, min_age))
        .collect()
}

fn is_older_than(path: &Path, min_age: Duration) -> bool {
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|age| age >= min_age)
}

/// Remove those of `dirs` that `in_use` doesn't claim. Returns the number removed.
pub(crate) fn remove_unused(dirs: Vec<PathBuf>, in_use: impl Fn(&Path) -> bool) -> usize {
    let mut removed = 0;
    for path in dirs {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[cfg(target_os = "linux")]
    #[test]
    fn a_folder_with_a_mapped_file_is_in_use() {
        let base = std::env::temp_dir().join(format!("gptme-mei-use-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let exe = base.join("sleep");
        fs::copy("/bin/sleep", &exe).unwrap();
        assert!(!is_mei_dir_in_use(&base));
        let mut child = std::process::Command::new(&exe).arg("30").spawn().unwrap();
        assert!(is_mei_dir_in_use(&base));
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(!is_mei_dir_in_use(&base));
        let _ = fs::remove_dir_all(&base);
    }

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

        assert!(find_mei_dirs_in(&base, MIN_AGE).is_empty());

        let dirs = find_mei_dirs_in(&base, Duration::ZERO);
        assert_eq!(dirs.len(), 2);
        let removed = remove_unused(dirs, |p| p == active_gptme);
        assert_eq!(removed, 1);
        assert!(!stale_gptme.exists());
        assert!(active_gptme.exists());
        assert!(other_app.exists());
        assert!(unrelated.exists());

        let _ = fs::remove_dir_all(&base);
    }
}
