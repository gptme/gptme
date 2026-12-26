//! IPC-driven desktop updater: non-modal update checks, download progress
//! events, deferred restart, and clear error messages.

use serde::{Deserialize, Serialize};
#[cfg(desktop)]
use std::sync::Mutex;
#[cfg(desktop)]
use tauri::{Emitter, Manager};
#[cfg(desktop)]
use tauri_plugin_updater::UpdaterExt;

pub(crate) const RELEASES_URL: &str = "https://github.com/gptme/gptme/releases/latest";
#[cfg(desktop)]
pub(crate) const UPDATE_AVAILABLE_EVENT: &str = "gptme-update-available";
#[cfg(desktop)]
pub(crate) const UPDATE_PROGRESS_EVENT: &str = "gptme-update-progress";
#[cfg(desktop)]
pub(crate) const UPDATE_READY_EVENT: &str = "gptme-update-ready";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateInfo {
    pub version: String,
    pub current_version: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateCheckResponse {
    pub available: bool,
    pub current_version: String,
    pub version: Option<String>,
    pub notes: Option<String>,
    pub unsupported_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateStatusResponse {
    pub current_version: String,
    pub available: Option<UpdateInfo>,
    pub installed_version: Option<String>,
}

#[cfg(desktop)]
#[derive(Debug, Clone, Serialize)]
pub(crate) struct UpdateProgressPayload {
    pub downloaded: u64,
    pub total: Option<u64>,
}

#[cfg(desktop)]
pub(crate) struct UpdaterState {
    pending: tokio::sync::Mutex<Option<tauri_plugin_updater::Update>>,
    available_info: Mutex<Option<UpdateInfo>>,
    installed_version: Mutex<Option<String>>,
}

#[cfg(desktop)]
impl UpdaterState {
    pub(crate) fn new() -> Self {
        Self {
            pending: tokio::sync::Mutex::new(None),
            available_info: Mutex::new(None),
            installed_version: Mutex::new(None),
        }
    }
}

#[cfg(not(desktop))]
pub(crate) struct UpdaterState;

#[cfg(not(desktop))]
impl UpdaterState {
    pub(crate) fn new() -> Self {
        Self
    }
}

/// Extract up to `max_sentences` clean sentences from release notes markdown.
pub(crate) fn summarize_release_notes(body: &str, max_sentences: usize) -> String {
    if max_sentences == 0 {
        return String::new();
    }
    let mut paragraphs = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("```")
            || trimmed.starts_with("---")
        {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches(['-', '*', '•', ' '])
            .replace("**", "")
            .replace('`', "");
        if !cleaned.is_empty() {
            paragraphs.push(cleaned);
        }
        if paragraphs.len() >= 6 {
            break;
        }
    }
    let joined = paragraphs.join(" ");
    if joined.is_empty() {
        return String::new();
    }

    let mut sentences = Vec::new();
    let mut start = 0;
    let bytes = joined.as_bytes();
    let mut i = 0;
    while i < bytes.len() && sentences.len() < max_sentences {
        let b = bytes[i];
        if (b == b'.' || b == b'!' || b == b'?')
            && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
        {
            let s = joined[start..=i].trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            start = i + 1;
        }
        i += 1;
    }
    if sentences.is_empty() {
        let truncated: String = joined.chars().take(240).collect();
        return truncated.trim().to_string();
    }
    sentences.join(" ")
}

/// Format an update install error so the user gets a clear reason and a link
/// to the download page instead of a raw OS error.
pub(crate) fn format_install_error(version: &str, err: &str) -> String {
    let lower = err.to_lowercase();
    if lower.contains("no such file or directory")
        || lower.contains("os error 2")
        || lower.contains("pkexec")
        || lower.contains("sudo")
    {
        return format!(
            "Could not install v{version} automatically because no privilege helper \
             (pkexec or sudo) was found. Download the installer from {RELEASES_URL} ({err})."
        );
    }
    format!(
        "Failed to install update v{version}: {err}. You can download it manually from {RELEASES_URL}."
    )
}

#[tauri::command]
pub(crate) fn get_app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) fn get_update_status(state: tauri::State<'_, UpdaterState>) -> UpdateStatusResponse {
    let available = state.available_info.lock().ok().and_then(|g| g.clone());
    let installed_version = state.installed_version.lock().ok().and_then(|g| g.clone());
    UpdateStatusResponse {
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        available,
        installed_version,
    }
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) fn get_update_status() -> UpdateStatusResponse {
    UpdateStatusResponse {
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        available: None,
        installed_version: None,
    }
}

#[cfg(desktop)]
fn updater_pubkey_configured(app: &tauri::AppHandle) -> bool {
    let pubkey = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|v| v.get("pubkey"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    !pubkey.is_empty() && !pubkey.starts_with("PLACEHOLDER")
}

#[cfg(desktop)]
async fn run_update_check(
    app: &tauri::AppHandle,
    state: &UpdaterState,
) -> Result<UpdateCheckResponse, String> {
    let current_version = env!("CARGO_PKG_VERSION").to_string();
    if !updater_pubkey_configured(app) {
        return Err("Updater signing key is not configured in this build.".to_string());
    }
    let updater = app
        .updater()
        .map_err(|e| format!("Updater is not available: {e}"))?;
    match updater.check().await {
        Ok(Some(update)) => {
            let version = update.version.clone();
            let notes = summarize_release_notes(update.body.as_deref().unwrap_or(""), 3);
            let info = UpdateInfo {
                version: version.clone(),
                current_version: current_version.clone(),
                notes: notes.clone(),
            };
            {
                let mut pending = state.pending.lock().await;
                *pending = Some(update);
            }
            if let Ok(mut guard) = state.available_info.lock() {
                *guard = Some(info.clone());
            }
            let _ = app.emit(UPDATE_AVAILABLE_EVENT, &info);
            Ok(UpdateCheckResponse {
                available: true,
                current_version,
                version: Some(version),
                notes: Some(notes),
                unsupported_reason: None,
            })
        }
        Ok(None) => Ok(UpdateCheckResponse {
            available: false,
            current_version,
            version: None,
            notes: None,
            unsupported_reason: None,
        }),
        Err(e) => Err(format!("Update check failed: {e}")),
    }
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) async fn check_for_update(
    app: tauri::AppHandle,
    state: tauri::State<'_, UpdaterState>,
) -> Result<UpdateCheckResponse, String> {
    run_update_check(&app, &state).await
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) async fn check_for_update() -> Result<UpdateCheckResponse, String> {
    Ok(UpdateCheckResponse {
        available: false,
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        version: None,
        notes: None,
        unsupported_reason: Some("android".to_string()),
    })
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) async fn install_update(
    app: tauri::AppHandle,
    state: tauri::State<'_, UpdaterState>,
) -> Result<(), String> {
    let update = {
        let mut pending = state.pending.lock().await;
        pending.take()
    }
    .ok_or_else(|| "No update is currently pending. Check for updates first.".to_string())?;

    let version = update.version.clone();
    log::info!("Downloading and installing update v{}", version);

    let app_for_progress = app.clone();
    let app_for_finish = app.clone();
    let version_for_finish = version.clone();
    let mut downloaded: u64 = 0;

    let result = update
        .download_and_install(
            move |chunk_length, content_length| {
                downloaded = downloaded.saturating_add(chunk_length as u64);
                let _ = app_for_progress.emit(
                    UPDATE_PROGRESS_EVENT,
                    UpdateProgressPayload {
                        downloaded,
                        total: content_length,
                    },
                );
            },
            move || {
                let _ = app_for_finish.emit(UPDATE_READY_EVENT, &version_for_finish);
            },
        )
        .await;

    match result {
        Ok(()) => {
            log::info!("Update v{} installed; waiting for user restart", version);
            if let Ok(mut guard) = state.installed_version.lock() {
                *guard = Some(version);
            }
            Ok(())
        }
        Err(e) => {
            let msg = format_install_error(&version, &e.to_string());
            log::error!("{}", msg);
            Err(msg)
        }
    }
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) async fn install_update() -> Result<(), String> {
    Err("In-app updates are not supported on this platform.".to_string())
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) fn restart_app(app: tauri::AppHandle) {
    log::info!("Restarting app to apply update");
    crate::cleanup_server_process(&app);
    app.restart();
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) fn restart_app() {}

#[cfg(desktop)]
pub(crate) async fn check_for_updates_background(app: tauri::AppHandle) {
    if std::env::var("GPTME_DISABLE_AUTO_UPDATE")
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
    {
        log::debug!("Update check disabled via GPTME_DISABLE_AUTO_UPDATE");
        return;
    }
    if !updater_pubkey_configured(&app) {
        log::debug!("Update check skipped: updater public key is not configured");
        return;
    }
    let Some(state) = app.try_state::<UpdaterState>() else {
        return;
    };
    match run_update_check(&app, &state).await {
        Ok(res) if res.available => {
            log::info!("Update available: v{}", res.version.unwrap_or_default());
        }
        Ok(_) => log::debug!("No update available"),
        Err(e) => log::warn!("{}", e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_up_to_three_sentences() {
        let body = "# v0.41.0\n\nWindow size is now saved. Updates show progress! Closing asks while running? Fourth sentence is dropped.";
        assert_eq!(
            summarize_release_notes(body, 3),
            "Window size is now saved. Updates show progress! Closing asks while running?"
        );
    }

    #[test]
    fn formats_missing_privilege_helper_error() {
        let msg = format_install_error("0.41.0", "No such file or directory (os error 2)");
        assert!(msg.contains("pkexec or sudo"));
        assert!(msg.contains(RELEASES_URL));
    }

    #[test]
    fn formats_generic_install_error_with_releases_url() {
        let msg = format_install_error("0.41.0", "signature mismatch");
        assert!(msg.contains("signature mismatch"));
        assert!(msg.contains(RELEASES_URL));
    }
}
