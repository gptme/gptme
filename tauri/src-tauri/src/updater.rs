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
#[cfg(desktop)]
pub(crate) const UPDATE_WITHDRAWN_EVENT: &str = "gptme-update-withdrawn";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateInfo {
    pub version: String,
    pub current_version: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateCheckResponse {
    pub available: bool,
    /// `version` is already downloaded and only waits for a restart.
    pub ready: bool,
    pub current_version: String,
    pub version: Option<String>,
    pub notes: Option<String>,
    pub unsupported_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateStatusResponse {
    pub current_version: String,
    pub available: Option<UpdateInfo>,
    pub ready_version: Option<String>,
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
    /// Windows only: a downloaded update that `restart_app` or closing the app
    /// installs. The installer ends the app there, so it can't run earlier.
    staged: tokio::sync::Mutex<Option<(tauri_plugin_updater::Update, Vec<u8>)>>,
    available_info: Mutex<Option<UpdateInfo>>,
    ready_version: Mutex<Option<String>>,
    /// Set while `install_update` runs, so a reloaded page that shows the Update
    /// button again can't start a second download and install on top of it.
    installing: std::sync::atomic::AtomicBool,
}

/// Holds `UpdaterState::installing` for one install; releases it on drop.
#[cfg(desktop)]
struct InstallGuard<'a>(&'a std::sync::atomic::AtomicBool);

#[cfg(desktop)]
impl<'a> InstallGuard<'a> {
    fn acquire(flag: &'a std::sync::atomic::AtomicBool) -> Option<Self> {
        use std::sync::atomic::Ordering;
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(flag))
    }
}

#[cfg(desktop)]
impl Drop for InstallGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(desktop)]
impl UpdaterState {
    pub(crate) fn new() -> Self {
        Self {
            pending: tokio::sync::Mutex::new(None),
            staged: tokio::sync::Mutex::new(None),
            available_info: Mutex::new(None),
            ready_version: Mutex::new(None),
            installing: std::sync::atomic::AtomicBool::new(false),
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

/// The release workflow writes a short summary into `latest.json`; only guard
/// against a manifest that carries the full release notes.
fn short_notes(body: &str) -> String {
    const MAX_CHARS: usize = 500;
    let body = body.trim();
    if body.chars().count() <= MAX_CHARS {
        return body.to_string();
    }
    let cut: String = body.chars().take(MAX_CHARS).collect();
    format!("{}…", cut.trim_end())
}

/// Whether installing a package can ask for the rights it needs. Only Linux
/// packages use a separate program for that.
#[cfg(desktop)]
fn has_privilege_helper() -> bool {
    if cfg!(not(target_os = "linux")) {
        return true;
    }
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path)
            .any(|dir| dir.join("pkexec").is_file() || dir.join("sudo").is_file())
    })
}

/// Format an update install error so the user gets a clear reason and a link
/// to the download page instead of a raw OS error.
pub(crate) fn format_install_error(version: &str, err: &str, has_helper: bool) -> String {
    if !has_helper && err.contains("(os error 2)") {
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
pub(crate) fn get_app_version(app: tauri::AppHandle) -> String {
    app.package_info().version.to_string()
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) fn get_update_status(
    app: tauri::AppHandle,
    state: tauri::State<'_, UpdaterState>,
) -> UpdateStatusResponse {
    let available = state.available_info.lock().ok().and_then(|g| g.clone());
    let ready_version = state.ready_version.lock().ok().and_then(|g| g.clone());
    UpdateStatusResponse {
        current_version: app.package_info().version.to_string(),
        available,
        ready_version,
    }
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) fn get_update_status() -> UpdateStatusResponse {
    UpdateStatusResponse {
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        available: None,
        ready_version: None,
    }
}

/// What a check found, given the update that already waits for a restart.
#[cfg(desktop)]
#[derive(Debug, PartialEq, Eq)]
enum CheckOutcome {
    /// An update is installed and waits for the restart. It stays the one the
    /// app offers, also when the server has a newer release or none any more:
    /// the restart installs the waiting one, and the next check finds the rest.
    Ready(String),
    Offer,
    Withdrawn,
}

#[cfg(desktop)]
fn classify_check(ready: Option<&str>, found: Option<&str>) -> CheckOutcome {
    match (ready, found) {
        (Some(ready), _) => CheckOutcome::Ready(ready.to_string()),
        (None, Some(_)) => CheckOutcome::Offer,
        (None, None) => CheckOutcome::Withdrawn,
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
    let current_version = app.package_info().version.to_string();
    if !updater_pubkey_configured(app) {
        return Err("Updater signing key is not configured in this build.".to_string());
    }
    let app_before_exit = app.clone();
    let updater = app
        .updater_builder()
        // Windows: runs right before the installer replaces and ends the app.
        .on_before_exit(move || prepare_exit(&app_before_exit))
        .build()
        .map_err(|e| format!("Updater is not available: {e}"))?;
    let found = match updater.check().await {
        Ok(found) => found,
        Err(e) => return Err(format!("Update check failed: {e}")),
    };
    // The running app is still the old version until the restart, so the
    // check finds the update again that is already waiting for it.
    let ready_version = state.ready_version.lock().ok().and_then(|g| g.clone());
    let found_version = found.as_ref().map(|u| u.version.clone());
    match classify_check(ready_version.as_deref(), found_version.as_deref()) {
        CheckOutcome::Ready(ready) => {
            let same = found_version.as_deref() == Some(ready.as_str());
            let notes = found
                .as_ref()
                .filter(|_| same)
                .map(|u| short_notes(u.body.as_deref().unwrap_or("")));
            let _ = app.emit(UPDATE_READY_EVENT, &ready);
            Ok(UpdateCheckResponse {
                available: false,
                ready: true,
                current_version,
                version: Some(ready),
                notes,
                unsupported_reason: None,
            })
        }
        CheckOutcome::Offer => {
            let update = found.expect("an offer has an update");
            let version = update.version.clone();
            let notes = short_notes(update.body.as_deref().unwrap_or(""));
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
                ready: false,
                current_version,
                version: Some(version),
                notes: Some(notes),
                unsupported_reason: None,
            })
        }
        CheckOutcome::Withdrawn => {
            // An earlier check offered a release that is gone now. A download
            // that is running keeps the update it has.
            if !state.installing.load(std::sync::atomic::Ordering::Acquire) {
                *state.pending.lock().await = None;
                if let Ok(mut guard) = state.available_info.lock() {
                    *guard = None;
                }
                let _ = app.emit(UPDATE_WITHDRAWN_EVENT, ());
            }
            Ok(UpdateCheckResponse {
                available: false,
                ready: false,
                current_version,
                version: None,
                notes: None,
                unsupported_reason: None,
            })
        }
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
        ready: false,
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        version: None,
        notes: None,
        unsupported_reason: Some("android".to_string()),
    })
}

/// Download the pending update and make it ready. Everywhere but on Windows it
/// is installed here and only needs a restart.
#[cfg(desktop)]
#[tauri::command]
pub(crate) async fn install_update(
    app: tauri::AppHandle,
    state: tauri::State<'_, UpdaterState>,
) -> Result<(), String> {
    let Some(_installing) = InstallGuard::acquire(&state.installing) else {
        return Err("An update is already being installed.".to_string());
    };
    let update =
        state.pending.lock().await.clone().ok_or_else(|| {
            "No update is currently pending. Check for updates first.".to_string()
        })?;
    let version = update.version.clone();
    log::info!("Downloading update v{}", version);

    let fail = |e: tauri_plugin_updater::Error| {
        let msg = format_install_error(&version, &e.to_string(), has_privilege_helper());
        log::error!("{}", msg);
        msg
    };
    let mut downloaded: u64 = 0;
    let bytes = update
        .download(
            |chunk_length, total| {
                downloaded = downloaded.saturating_add(chunk_length as u64);
                let _ = app.emit(
                    UPDATE_PROGRESS_EVENT,
                    UpdateProgressPayload { downloaded, total },
                );
            },
            || {},
        )
        .await
        .map_err(fail)?;

    if cfg!(windows) {
        *state.staged.lock().await = Some((update, bytes));
    } else {
        // May wait for a password prompt, so keep it off the async workers.
        tauri::async_runtime::spawn_blocking(move || update.install(bytes))
            .await
            .map_err(|e| format_install_error(&version, &e.to_string(), has_privilege_helper()))?
            .map_err(fail)?;
    }
    log::info!("Update v{} is ready; waiting for user restart", version);
    if let Ok(mut guard) = state.ready_version.lock() {
        *guard = Some(version.clone());
    }
    let _ = app.emit(UPDATE_READY_EVENT, &version);
    Ok(())
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) async fn install_update() -> Result<(), String> {
    Err("In-app updates are not supported on this platform.".to_string())
}

#[cfg(desktop)]
#[tauri::command]
pub(crate) async fn restart_app(
    app: tauri::AppHandle,
    state: tauri::State<'_, UpdaterState>,
) -> Result<(), String> {
    log::info!("Restarting app to apply update");
    if let Some((update, bytes)) = state.staged.lock().await.as_ref() {
        // Does not return on success: the installer starts the new version.
        let Err(e) = update.install(bytes) else {
            return Ok(());
        };
        // The server was stopped for the installer, but the app stays open.
        if let Err(e) = crate::start_server(app.state()).await {
            log::error!("Could not start the server again: {}", e);
        }
        return Err(format_install_error(
            &update.version,
            &e.to_string(),
            has_privilege_helper(),
        ));
    }
    prepare_exit(&app);
    app.restart();
}

/// Windows: install an update that waits for a restart now that the app closes
/// anyway. Ends the process without starting the new version.
#[cfg(desktop)]
pub(crate) fn install_staged_on_close(app: &tauri::AppHandle) {
    let Some(state) = app.try_state::<UpdaterState>() else {
        return;
    };
    let Ok(mut staged) = state.staged.try_lock() else {
        return;
    };
    if let Some((update, bytes)) = staged.take() {
        log::info!("Installing update v{} on close", update.version);
        if let Err(e) = update.restart_after_install(false).install(bytes) {
            log::error!("Could not install the update on close: {}", e);
        }
    }
}

/// Stop the server and keep the window's place before the process is replaced.
#[cfg(desktop)]
fn prepare_exit(app: &tauri::AppHandle) {
    use tauri_plugin_window_state::AppHandleExt;
    // On the main thread only: the plugin holds its lock while it asks that
    // thread for the window's size, and a window being moved waits there for
    // the same lock. Called on the main thread, this runs at once.
    let (done, saved) = std::sync::mpsc::channel();
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        let _ = done.send(handle.save_window_state(window_state_flags()));
    });
    if let Ok(Err(e)) = saved.recv() {
        log::warn!("Could not save the window state: {}", e);
    }
    crate::cleanup_server_process(app);
}

/// What is kept of the window between two starts.
#[cfg(desktop)]
pub(crate) fn window_state_flags() -> tauri_plugin_window_state::StateFlags {
    use tauri_plugin_window_state::StateFlags;
    let set = |name| std::env::var(name).unwrap_or_default();
    if cfg!(target_os = "linux") && draws_own_frame(&set("WAYLAND_DISPLAY"), &set("GDK_BACKEND")) {
        return StateFlags::all() - StateFlags::SIZE;
    }
    StateFlags::all()
}

/// On Wayland GTK may draw the title bar itself. The size that is saved then
/// includes it and the size that is restored does not, so the window would
/// grow at every start.
#[cfg(desktop)]
fn draws_own_frame(wayland_display: &str, gdk_backend: &str) -> bool {
    !wayland_display.is_empty() && !gdk_backend.starts_with("x11")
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

    #[cfg(desktop)]
    #[test]
    fn second_install_is_refused_until_the_first_ends() {
        let flag = std::sync::atomic::AtomicBool::new(false);
        let first = InstallGuard::acquire(&flag).expect("first install starts");
        assert!(InstallGuard::acquire(&flag).is_none());
        drop(first);
        assert!(InstallGuard::acquire(&flag).is_some());
    }

    #[cfg(desktop)]
    #[test]
    fn a_waiting_update_stays_the_offer_and_a_gone_one_is_withdrawn() {
        use CheckOutcome::*;
        assert_eq!(classify_check(None, Some("0.41.0")), Offer);
        assert_eq!(classify_check(None, None), Withdrawn);
        assert_eq!(
            classify_check(Some("0.41.0"), Some("0.41.0")),
            Ready("0.41.0".into())
        );
        // A newer release must not hide the installed one behind the banner.
        assert_eq!(
            classify_check(Some("0.41.0"), Some("0.42.0")),
            Ready("0.41.0".into())
        );
        assert_eq!(classify_check(Some("0.41.0"), None), Ready("0.41.0".into()));
    }

    #[cfg(desktop)]
    #[test]
    fn the_size_is_not_kept_where_gtk_draws_the_frame() {
        assert!(draws_own_frame("wayland-0", ""));
        assert!(draws_own_frame("wayland-0", "wayland,x11"));
        assert!(!draws_own_frame("wayland-0", "x11"));
        assert!(!draws_own_frame("", ""));
    }

    #[test]
    fn keeps_a_summary_and_shortens_full_notes() {
        assert_eq!(short_notes(" Fixes only.\n"), "Fixes only.");
        let long = short_notes(&"ä".repeat(2000));
        assert_eq!(long.chars().count(), 501);
        assert!(long.ends_with('…'));
    }

    #[test]
    fn formats_missing_privilege_helper_error() {
        let msg = format_install_error("0.41.0", "No such file or directory (os error 2)", false);
        assert!(msg.contains("pkexec or sudo"));
        // Another missing file must not be blamed on the helper.
        let other = format_install_error("0.41.0", "No such file or directory (os error 2)", true);
        assert!(!other.contains("pkexec"));
        assert!(msg.contains(RELEASES_URL));
    }

    #[test]
    fn formats_generic_install_error_with_releases_url() {
        let msg = format_install_error("0.41.0", "signature mismatch", true);
        assert!(msg.contains("signature mismatch"));
        assert!(msg.contains(RELEASES_URL));
    }
}
