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
/// An install failed. A page reloaded during the download did not start it and
/// would otherwise show its progress bar for good.
#[cfg(desktop)]
pub(crate) const UPDATE_FAILED_EVENT: &str = "gptme-update-failed";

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
    /// A download or install runs, so a reloaded page shows it instead of the
    /// Update button.
    pub installing: bool,
    pub progress: Option<UpdateProgressPayload>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct UpdateProgressPayload {
    pub downloaded: u64,
    pub total: Option<u64>,
}

#[cfg(desktop)]
pub(crate) struct UpdaterState {
    offer: Mutex<Offer<tauri_plugin_updater::Update>>,
    /// Windows only: a downloaded update that `restart_app` or closing the app
    /// installs. The installer ends the app there, so it can't run earlier.
    staged: tokio::sync::Mutex<Option<(tauri_plugin_updater::Update, Vec<u8>)>>,
    ready_version: Mutex<Option<String>>,
    /// The download's last progress, for a page reloaded during it.
    progress: Mutex<Option<UpdateProgressPayload>>,
    /// Admission stays held through terminal-event publication, so a retry
    /// cannot publish progress before the previous install's failure or ready.
    installing: std::sync::atomic::AtomicBool,
}

/// Holds `UpdaterState::installing` and its progress for one install.
#[cfg(desktop)]
struct InstallGuard<'a>(&'a UpdaterState);

#[cfg(desktop)]
impl<'a> InstallGuard<'a> {
    fn acquire(state: &'a UpdaterState) -> Option<Self> {
        use std::sync::atomic::Ordering;
        // Status reads take this lock too: installing and its initial progress
        // must become visible together. A refused duplicate must change neither.
        let mut progress = state.progress.lock().unwrap_or_else(|e| e.into_inner());
        state
            .installing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        *progress = Some(UpdateProgressPayload {
            downloaded: 0,
            total: None,
        });
        Some(Self(state))
    }

    fn finish(self, publish: impl FnOnce()) {
        // Status must already say stopped when the event is delivered, but
        // admission stays held until publication returns and this guard drops.
        *self.0.progress.lock().unwrap_or_else(|e| e.into_inner()) = None;
        publish();
    }
}

#[cfg(desktop)]
impl Drop for InstallGuard<'_> {
    fn drop(&mut self) {
        let mut progress = self.0.progress.lock().unwrap_or_else(|e| e.into_inner());
        *progress = None;
        self.0
            .installing
            .store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(desktop)]
impl UpdaterState {
    pub(crate) fn new() -> Self {
        Self {
            offer: Mutex::new(Offer::default()),
            staged: tokio::sync::Mutex::new(None),
            ready_version: Mutex::new(None),
            progress: Mutex::new(None),
            installing: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn offer(&self) -> std::sync::MutexGuard<'_, Offer<tauri_plugin_updater::Update>> {
        self.offer.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The update on offer, and which check put it there. Checks overlap (the one
/// at the start and "Check for updates"), and the one that started last has
/// the server's newest answer, so an older result that arrives later is dropped.
#[cfg(desktop)]
#[derive(Debug)]
struct Offer<U> {
    started: u64,
    applied: u64,
    pending: Option<(U, UpdateInfo)>,
}

#[cfg(desktop)]
impl<U> Default for Offer<U> {
    fn default() -> Self {
        Self {
            started: 0,
            applied: 0,
            pending: None,
        }
    }
}

#[cfg(desktop)]
impl<U> Offer<U> {
    /// Called before a check asks the server.
    fn begin_check(&mut self) -> u64 {
        self.started += 1;
        self.started
    }

    /// Whether the check with this ticket may set the offer: no check that
    /// started after it has set it already.
    fn accept(&mut self, ticket: u64) -> bool {
        if ticket < self.applied {
            return false;
        }
        self.applied = ticket;
        true
    }

    fn info(&self) -> Option<UpdateInfo> {
        self.pending.as_ref().map(|(_, info)| info.clone())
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
pub(crate) fn get_update_status<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    state: tauri::State<'_, UpdaterState>,
) -> UpdateStatusResponse {
    // Under the offer's lock, which is also held while an offer event is sent,
    // so this is never older than the last such event.
    let offer = state.offer();
    let progress = state.progress.lock().unwrap_or_else(|e| e.into_inner());
    // Progress is present from admission until completion. Admission itself
    // stays held a little longer, until the terminal event has been published.
    let installing = progress.is_some();
    UpdateStatusResponse {
        current_version: app.package_info().version.to_string(),
        available: offer.info(),
        ready_version: state.ready_version.lock().ok().and_then(|g| g.clone()),
        installing,
        progress: installing.then(|| progress.clone()).flatten(),
    }
}

#[cfg(not(desktop))]
#[tauri::command]
pub(crate) fn get_update_status() -> UpdateStatusResponse {
    UpdateStatusResponse {
        current_version: env!("CARGO_PKG_VERSION").to_string(),
        available: None,
        ready_version: None,
        installing: false,
        progress: None,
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
    let ticket = state.offer().begin_check();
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
    // Held until the event is sent, so events and status leave in the order of
    // the changes, and a check that started later can't be overtaken.
    let mut offer = state.offer();
    if !offer.accept(ticket) {
        log::debug!("Dropping the result of an update check that a later one replaced");
        return Ok(current_response(state, &offer, current_version));
    }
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
            offer.pending = Some((update, info.clone()));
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
                offer.pending = None;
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

/// What the app offers now, for a check whose own result was dropped.
#[cfg(desktop)]
fn current_response(
    state: &UpdaterState,
    offer: &Offer<tauri_plugin_updater::Update>,
    current_version: String,
) -> UpdateCheckResponse {
    let ready = state.ready_version.lock().ok().and_then(|g| g.clone());
    let info = offer.info();
    UpdateCheckResponse {
        available: ready.is_none() && info.is_some(),
        ready: ready.is_some(),
        current_version,
        version: ready
            .clone()
            .or_else(|| info.as_ref().map(|i| i.version.clone())),
        notes: info
            .filter(|i| ready.as_deref().is_none_or(|r| r == i.version))
            .map(|i| i.notes),
        unsupported_reason: None,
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
pub(crate) async fn install_update<R: tauri::Runtime>(
    app: tauri::AppHandle<R>,
    state: tauri::State<'_, UpdaterState>,
) -> Result<(), String> {
    let Some(installing) = InstallGuard::acquire(&state) else {
        return Err("An update is already being installed.".to_string());
    };
    let update = state
        .offer()
        .pending
        .as_ref()
        .map(|(update, _)| update.clone());
    let Some(update) = update else {
        let msg = "No update is currently pending. Check for updates first.".to_string();
        // A reloaded page may have sampled installing after the guard was
        // acquired. Finish that transient install just like a download failure.
        installing.finish(|| {
            let _ = app.emit(UPDATE_FAILED_EVENT, &msg);
        });
        return Err(msg);
    };
    let version = update.version.clone();
    log::info!("Downloading update v{}", version);

    let result = download_and_install(&app, &state, update).await;
    if result.is_ok() {
        log::info!("Update v{} is ready; waiting for user restart", version);
        if let Ok(mut guard) = state.ready_version.lock() {
            *guard = Some(version.clone());
        }
    }
    installing.finish(|| {
        if let Err(msg) = &result {
            log::error!("{}", msg);
            // Also for a page reloaded during the download, which did not start it.
            let _ = app.emit(UPDATE_FAILED_EVENT, msg);
        } else {
            let _ = app.emit(UPDATE_READY_EVENT, &version);
        }
    });
    result
}

#[cfg(desktop)]
async fn download_and_install<R: tauri::Runtime>(
    app: &tauri::AppHandle<R>,
    state: &UpdaterState,
    update: tauri_plugin_updater::Update,
) -> Result<(), String> {
    let version = update.version.clone();
    let fail = |e: tauri_plugin_updater::Error| {
        format_install_error(&version, &e.to_string(), has_privilege_helper())
    };
    let mut downloaded: u64 = 0;
    let bytes = update
        .download(
            |chunk_length, total| {
                downloaded = downloaded.saturating_add(chunk_length as u64);
                let payload = UpdateProgressPayload { downloaded, total };
                if let Ok(mut guard) = state.progress.lock() {
                    *guard = Some(payload.clone());
                }
                let _ = app.emit(UPDATE_PROGRESS_EVENT, payload);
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
        let state = UpdaterState::new();
        let first = InstallGuard::acquire(&state).expect("first install starts");
        assert!(InstallGuard::acquire(&state).is_none());
        drop(first);
        assert!(InstallGuard::acquire(&state).is_some());
    }

    #[cfg(desktop)]
    #[test]
    fn a_finished_install_clears_its_progress_before_a_retry_starts() {
        let app = tauri::test::mock_builder()
            .manage(UpdaterState::new())
            .build(tauri::test::mock_context(tauri::test::noop_assets()))
            .unwrap();
        let state = app.state::<UpdaterState>();
        let first = InstallGuard::acquire(&state).unwrap();
        // The real download callback stores this before an install fails.
        *state.progress.lock().unwrap() = Some(UpdateProgressPayload {
            downloaded: 100,
            total: Some(100),
        });
        drop(first);
        assert_eq!(*state.progress.lock().unwrap(), None);
        let finished = get_update_status(app.handle().clone(), app.state());
        assert!(!finished.installing);
        assert_eq!(finished.progress, None);

        let _retry = InstallGuard::acquire(&state).unwrap();
        // The command a reloaded page calls, before looking up the offer or
        // receiving any download chunks.
        let retry = get_update_status(app.handle().clone(), app.state());
        assert!(retry.installing);
        assert_eq!(
            retry.progress,
            Some(UpdateProgressPayload {
                downloaded: 0,
                total: None,
            })
        );
    }

    #[cfg(desktop)]
    #[tokio::test]
    async fn a_missing_offer_notifies_a_reloaded_page_that_the_install_ended() {
        use tauri::Listener;
        let app = tauri::test::mock_builder()
            .manage(UpdaterState::new())
            .build(tauri::test::mock_context(tauri::test::noop_assets()))
            .unwrap();
        let (sent, received) = std::sync::mpsc::channel();
        let handle = app.handle().clone();
        app.listen(UPDATE_FAILED_EVENT, move |event| {
            let status = get_update_status(handle.clone(), handle.state());
            // A retry must not begin publishing progress before this terminal
            // event has finished delivery, even though status says it ended.
            let retry_started = InstallGuard::acquire(&handle.state()).is_some();
            sent.send((event.payload().to_string(), status, retry_started))
                .unwrap();
        });

        // The real command, invoked by a stale Update button after withdrawal.
        let err = install_update(app.handle().clone(), app.state())
            .await
            .unwrap_err();
        let (payload, status, retry_started) = received.try_recv().expect("failure event sent");
        assert_eq!(serde_json::from_str::<String>(&payload).unwrap(), err);
        assert!(!status.installing);
        assert_eq!(status.progress, None);
        assert!(
            !retry_started,
            "retry admitted before failure publication ended"
        );
        assert!(InstallGuard::acquire(&app.state()).is_some());
    }

    #[cfg(desktop)]
    #[test]
    fn a_refused_duplicate_install_does_not_reset_the_running_download() {
        let state = UpdaterState::new();
        let _first = InstallGuard::acquire(&state).unwrap();
        let progress = UpdateProgressPayload {
            downloaded: 50,
            total: Some(100),
        };
        *state.progress.lock().unwrap() = Some(progress.clone());
        assert!(InstallGuard::acquire(&state).is_none());
        assert_eq!(*state.progress.lock().unwrap(), Some(progress));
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

    fn info(version: &str) -> UpdateInfo {
        UpdateInfo {
            version: version.into(),
            current_version: "0.40.0".into(),
            notes: String::new(),
        }
    }

    /// The check at the start finds a release, "Check for updates" starts later
    /// and finds it withdrawn, and answers first.
    #[cfg(desktop)]
    #[test]
    fn an_older_check_that_answers_late_does_not_bring_a_withdrawn_offer_back() {
        let mut offer = Offer::<&str>::default();
        let startup = offer.begin_check();
        let manual = offer.begin_check();

        assert!(offer.accept(manual));
        offer.pending = None;

        assert!(!offer.accept(startup));
        assert!(offer.info().is_none());
    }

    #[cfg(desktop)]
    #[test]
    fn checks_that_answer_in_order_each_set_the_offer() {
        let mut offer = Offer::<&str>::default();
        let first = offer.begin_check();
        let second = offer.begin_check();

        assert!(offer.accept(first));
        offer.pending = Some(("update", info("0.41.0")));
        assert!(offer.accept(second));
        offer.pending = None;
        assert!(offer.info().is_none());

        // A check after both still sets it.
        let third = offer.begin_check();
        assert!(offer.accept(third));
        offer.pending = Some(("update", info("0.41.1")));
        assert_eq!(offer.info().map(|i| i.version), Some("0.41.1".into()));
    }

    #[test]
    fn the_status_carries_the_running_download() {
        let status = UpdateStatusResponse {
            current_version: "0.40.0".into(),
            available: Some(info("0.41.0")),
            ready_version: None,
            installing: true,
            progress: Some(UpdateProgressPayload {
                downloaded: 5,
                total: Some(10),
            }),
        };
        let json = serde_json::to_value(&status).unwrap();
        assert_eq!(json["installing"], true);
        assert_eq!(json["progress"]["downloaded"], 5);
        assert_eq!(json["progress"]["total"], 10);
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
