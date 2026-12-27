//! Linux: makes the desktop entry for `gptme://` links readable for xdg-utils.

use tauri::Manager;

/// Take the quotes off the program in a desktop entry's `Exec=` line, unless the
/// path needs them. `None` when there is nothing to change.
fn unquote_exec(entry: &str) -> Option<String> {
    let rest = &entry[entry.find("\nExec=\"")? + "\nExec=\"".len()..];
    let program = &rest[..rest.find('"')?];
    let is_plain = |c: char| c.is_alphanumeric() || "/._+-@,:".contains(c);
    (!program.is_empty() && program.chars().all(is_plain)).then(|| {
        entry.replacen(
            &format!("\nExec=\"{program}\""),
            &format!("\nExec={program}"),
            1,
        )
    })
}

/// tauri-plugin-deep-link writes `Exec="/path/to/app" %u`. Without a desktop
/// environment (i3, Sway), xdg-mime and xdg-open look for a program whose name
/// includes the quotes, find none, and hand `gptme://callback` back to the
/// browser: the sign-in ends in an empty tab. The plugin writes the quotes again
/// on every start, so this runs after each registration.
pub(crate) fn unquote(app: &tauri::AppHandle) -> Result<(), Box<dyn std::error::Error>> {
    // The same name the plugin gives the file.
    let exe = tauri::utils::platform::current_exe()?;
    let name = exe.file_name().unwrap_or_default().to_string_lossy();
    let path = app
        .path()
        .data_dir()?
        .join("applications")
        .join(format!("{name}-handler.desktop"));
    if let Some(entry) = unquote_exec(&std::fs::read_to_string(&path)?) {
        std::fs::write(&path, entry)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::unquote_exec;

    #[test]
    fn test_unquote_exec_takes_quotes_off_a_plain_path() {
        let entry = "[Desktop Entry]\nName=gptme\nExec=\"/home/sam/gptme_0.41.1_amd64.AppImage\" %u\nTerminal=false\n";
        assert_eq!(
            unquote_exec(entry).as_deref(),
            Some("[Desktop Entry]\nName=gptme\nExec=/home/sam/gptme_0.41.1_amd64.AppImage %u\nTerminal=false\n")
        );
    }

    #[test]
    fn test_unquote_exec_knows_letters_beyond_ascii() {
        assert_eq!(
            unquote_exec("[Desktop Entry]\nExec=\"/home/jörg/gptme\" %u\n").as_deref(),
            Some("[Desktop Entry]\nExec=/home/jörg/gptme %u\n")
        );
    }

    #[test]
    fn test_unquote_exec_keeps_quotes_a_path_needs() {
        for path in [
            "/home/sam/My Apps/gptme.AppImage",
            "/opt/a$b/gptme",
            "/opt/100%/gptme",
        ] {
            assert_eq!(
                unquote_exec(&format!("[Desktop Entry]\nExec=\"{path}\" %u\n")),
                None
            );
        }
        assert_eq!(
            unquote_exec("[Desktop Entry]\nExec=/usr/bin/gptme-tauri %u\n"),
            None
        );
    }
}
