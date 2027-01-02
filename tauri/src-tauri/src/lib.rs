#[cfg(desktop)]
use std::collections::VecDeque;
#[cfg(desktop)]
use std::net::TcpListener;
// Not desktop-only: `server_port()` and `ActiveWorkState` are compiled for mobile too.
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Arc;
#[cfg(desktop)]
use std::sync::Mutex;

use tauri::{Emitter, Manager};
use tauri_plugin_deep_link::DeepLinkExt;
#[cfg(desktop)]
use tauri_plugin_dialog::{
    DialogExt, MessageDialogBuilder, MessageDialogButtons, MessageDialogKind,
};
use tauri_plugin_log::{Target, TargetKind};
#[cfg(desktop)]
use tauri_plugin_shell::process::CommandChild;
#[cfg(desktop)]
use tauri_plugin_shell::ShellExt;

mod computer_permissions;
#[cfg(target_os = "linux")]
mod deep_link_handler;
mod downloads;
mod lan_access;
#[cfg(target_os = "macos")]
mod macos_quit;
#[cfg(desktop)]
mod mei_cleanup;
mod private_dirs;
mod redact;
mod updater;
use lan_access::{disable_lan_access, enable_lan_access, get_lan_access_status, LanAccess};

const GPTME_SERVER_PORT: u16 = 5700;
const SERVER_TOKEN_ENV: &str = "GPTME_SERVER_TOKEN";

/// Port picked at startup when the configured one is held by something we
/// cannot reuse (see `resolve_server_port`). 0 means "none chosen".
static CHOSEN_SERVER_PORT: AtomicU16 = AtomicU16::new(0);

/// The port from `GPTME_SERVER_PORT`, if it is set to a valid port.
fn explicit_server_port() -> Option<u16> {
    std::env::var("GPTME_SERVER_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
}

/// Returns the port gptme-server should bind to.
/// Override at run time with `GPTME_SERVER_PORT=<port>` for development or
/// testing in environments where the default port is already occupied. Without
/// an override, this is 5700 unless startup found it taken by something else
/// and chose a free port instead.
pub(crate) fn server_port() -> u16 {
    match CHOSEN_SERVER_PORT.load(Ordering::Relaxed) {
        0 => explicit_server_port().unwrap_or(GPTME_SERVER_PORT),
        port => port,
    }
}

#[cfg(desktop)]
fn generate_server_token() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("OS randomness unavailable");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
#[cfg(not(desktop))]
const LOCAL_SERVER_UNSUPPORTED: &str =
    "Local gptme-server management is desktop-only. Connect to a remote gptme instance instead.";

#[cfg(desktop)]
pub(crate) fn is_port_available(port: u16) -> bool {
    TcpListener::bind(format!("127.0.0.1:{}", port)).is_ok()
}

/// Ask the OS for a free loopback port.
#[cfg(desktop)]
fn free_local_port() -> Option<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").ok()?;
    listener.local_addr().ok().map(|addr| addr.port())
}

/// Decide which port the bundled server should use, given `preferred`.
///
/// The port is kept when it is free, or when a server we can use already answers
/// there. When something else holds it (another user's gptme-server, which needs
/// a token we do not have, or any other program), a free port is chosen, so the
/// app works next to it. An explicit `GPTME_SERVER_PORT` is always kept, and a
/// conflict there is reported as before.
#[cfg(desktop)]
async fn resolve_server_port(preferred: u16, explicit: bool) -> u16 {
    if explicit || is_port_available(preferred) {
        return preferred;
    }
    if matches!(probe_server(preferred).await, ServerProbe::Usable) {
        return preferred;
    }
    match free_local_port() {
        Some(port) => {
            log::warn!(
                "Port {preferred} is held by something this app cannot use; \
                 starting gptme-server on port {port} instead"
            );
            port
        }
        None => preferred,
    }
}

/// Returns the PID listening on `port` (LISTEN state), excluding our own.
/// Used to identity-check a port holder before killing it.
#[cfg(unix)]
pub(crate) fn server_pid_on_port(port: u16) -> Option<u32> {
    let my_pid = std::process::id();
    let output = std::process::Command::new("lsof")
        .args(["-ti", &format!(":{}", port), "-sTCP:LISTEN"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .filter_map(|s| s.parse::<u32>().ok())
        .find(|pid| *pid != my_pid)
}

#[cfg(windows)]
pub(crate) fn server_pid_on_port(port: u16) -> Option<u32> {
    let output = std::process::Command::new("netstat")
        .args(["-ano"])
        .output()
        .ok()?;
    let port_suffix = format!(":{}", port);
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.contains("LISTENING") {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if !cols.get(1).copied().unwrap_or("").ends_with(&port_suffix) {
            continue;
        }
        if let Some(pid_str) = cols.last() {
            if let Ok(pid) = pid_str.parse::<u32>() {
                if pid != std::process::id() {
                    return Some(pid);
                }
            }
        }
    }
    None
}

/// Best-effort identity check: does `pid` look like a gptme-server process?
/// Checks the command line and executable path for the gptme-server binary
/// name (both `gptme-server` and the Python module form `gptme_server`).
#[cfg(unix)]
pub(crate) fn pid_is_gptme_server(pid: u32, token: Option<&str>) -> bool {
    let matches = |s: &str| s.contains("gptme-server") || s.contains("gptme_server");

    // Linux: /proc is available and cheap.
    #[cfg(target_os = "linux")]
    {
        if let Ok(cmdline) = std::fs::read_to_string(format!("/proc/{pid}/cmdline")) {
            if matches(&cmdline.replace('\0', " ")) {
                return true;
            }
        }
        if let Ok(exe) = std::fs::read_link(format!("/proc/{pid}/exe")) {
            if matches(&exe.to_string_lossy()) {
                return true;
            }
        }
        // Decisive fallback: a server we spawned carries our bearer token in
        // its environment (SERVER_TOKEN_ENV). A PyInstaller onefile child can
        // have a cmdline like `/tmp/_MEIxxxx/gptme-server` that the string
        // match above misses, but its /proc/<pid>/environ still contains the
        // token we passed at spawn — proof of identity no foreign process can
        // produce. Compared in memory only; the token is never logged.
        if let Some(token) = token {
            if let Ok(environ) = std::fs::read_to_string(format!("/proc/{pid}/environ")) {
                if environ
                    .split('\0')
                    .any(|kv| kv == format!("{SERVER_TOKEN_ENV}={token}"))
                {
                    return true;
                }
            }
        }
        false
    }

    // macOS and other POSIX (no /proc): use `ps -p PID -o command=`.
    #[cfg(not(target_os = "linux"))]
    {
        let output = std::process::Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "command="])
            .output();
        output
            .map(|o| matches(&String::from_utf8_lossy(&o.stdout)))
            .unwrap_or(false)
    }
}

#[cfg(windows)]
pub(crate) fn pid_is_gptme_server(pid: u32, _token: Option<&str>) -> bool {
    // PowerShell CIM query (wmic is deprecated on Windows 11+).
    // NOTE: the token-based /proc/<pid>/environ identity check is Linux-only;
    // Windows has no cheap equivalent, so identity stays cmdline-based there.
    let output = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!("(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"),
        ])
        .output();
    output
        .map(|o| {
            let cmdline = String::from_utf8_lossy(&o.stdout).to_lowercase();
            cmdline.contains("gptme-server") || cmdline.contains("gptme_server")
        })
        .unwrap_or(false)
}

#[cfg(desktop)]
async fn is_server_responsive(port: u16) -> bool {
    use std::time::Duration;
    use tokio::net::TcpStream;
    use tokio::time::timeout;
    let addr = format!("127.0.0.1:{}", port);
    timeout(Duration::from_millis(500), TcpStream::connect(&addr))
        .await
        .map(|r| r.is_ok())
        .unwrap_or(false)
}

/// Outcome of probing an existing gptme-server to decide whether this app can
/// reuse it.
#[cfg(desktop)]
#[derive(Debug, PartialEq, Eq)]
enum ServerProbe {
    /// Nothing there, or not a gptme-server the app can use (no parseable HTTP
    /// response, an error status, or some other program's web server).
    Unreachable,
    /// A gptme-server that accepts requests without a token.
    Usable,
    /// Responded but rejected the request as unauthenticated (401/403). The app
    /// has no token for it, so silently reusing it would 401 every API call.
    AuthRequired,
}

/// Parse the numeric status code from an HTTP/1.x status line, e.g.
/// `"HTTP/1.1 401 Unauthorized"`. Returns `None` if the bytes don't begin with
/// a recognizable HTTP status line.
#[cfg(desktop)]
fn parse_http_status(bytes: &[u8]) -> Option<u16> {
    // Only the status line has to be text; the body may be anything.
    let end = bytes
        .iter()
        .position(|&b| b == b'\n')
        .unwrap_or(bytes.len());
    let line = std::str::from_utf8(&bytes[..end]).ok()?;
    let mut parts = line.split_whitespace();
    let version = parts.next()?;
    if !version.starts_with("HTTP/") {
        return None;
    }
    parts.next()?.parse::<u16>().ok()
}

/// Probe an occupied port with a real HTTP request to decide whether this app
/// can reuse the server there. A bare TCP connect (`is_server_responsive`)
/// cannot distinguish a usable server from a leftover auth-gated one that 401s
/// every API call, leaving the app silently degraded (gptme/gptme#2457,
/// finding F2). Uses a minimal raw HTTP/1.1 request over the existing tokio
/// `TcpStream` so we don't pull in a full HTTP client dependency. `/api/v2/models`
/// is auth-gated, so it cleanly separates 2xx (usable) from 401/403 (auth-gated).
/// Another program can answer 2xx there too (a single-page app serves any path),
/// so a 2xx only counts when `/api/v2` also names itself as the gptme API.
#[cfg(desktop)]
async fn probe_server(port: u16) -> ServerProbe {
    match http_get_local(port, "/api/v2/models").await {
        Some((401 | 403, _)) => ServerProbe::AuthRequired,
        Some((200..=299, _)) => match http_get_local(port, "/api/v2").await {
            Some((200..=299, body)) if body.contains(GPTME_API_MARKER) => ServerProbe::Usable,
            _ => ServerProbe::Unreachable,
        },
        // Any other status, connect/read failure, non-HTTP response or timeout:
        // treat as not-reusable so we never silently adopt a port held by
        // something that isn't a working gptme-server.
        _ => ServerProbe::Unreachable,
    }
}

/// The `message` field of gptme-server's `/api/v2` root.
#[cfg(desktop)]
const GPTME_API_MARKER: &str = "gptme v2 API";

/// `GET path` from a loopback server, returning the status and the response
/// (headers and body, capped at 16 KiB).
#[cfg(desktop)]
async fn http_get_local(port: u16, path: &str) -> Option<(u16, String)> {
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::time::timeout;

    let mut response = Vec::new();
    let request = async {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.ok()?;
        let request =
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
        stream.write_all(request.as_bytes()).await.ok()?;
        stream.take(16 * 1024).read_to_end(&mut response).await.ok()
    };
    // A server that ignores `Connection: close` runs into the timeout; what it
    // sent until then is still in `response`.
    let _ = timeout(Duration::from_millis(750), request).await;
    let status = parse_http_status(&response)?;
    Some((status, String::from_utf8_lossy(&response).into_owned()))
}

#[cfg(desktop)]
struct ServerProcess {
    pub(crate) child: Arc<Mutex<Option<CommandChild>>>,
    // True if we started or reused a gptme-server; false if startup failed
    // (port occupied by an unresponsive foreign process).  Used in cleanup to
    // avoid killing a process that we never owned.
    pub(crate) owns_port: Arc<AtomicBool>,
    // Bearer token shared only with the sidecar and the Tauri webview.
    pub(crate) token: String,
    // Held at app setup so #[tauri::command] functions that need the handle
    // can fetch it from state instead of taking AppHandle as a command
    // parameter — the latter would break tests because AppHandle does not
    // implement Deserialize for MockRuntime command dispatch.
    pub(crate) app_handle: Arc<Mutex<Option<tauri::AppHandle>>>,
}

// Non-desktop stub so LAN command signatures stay identical across platforms.
#[cfg(not(desktop))]
struct ServerProcess;

#[derive(Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
struct ServerStatus {
    running: bool,
    port: u16,
    port_available: bool,
    manages_local_server: bool,
    existing_server_detected: bool,
    auth_token: Option<String>,
}

#[cfg(desktop)]
#[tauri::command]
async fn get_server_status(state: tauri::State<'_, ServerProcess>) -> Result<ServerStatus, String> {
    let running = state
        .child
        .lock()
        .map(|guard| guard.is_some())
        .unwrap_or(false);
    let port_available = is_port_available(server_port());
    // Only probe TCP when the port is occupied but we're not managing it —
    // avoids false-positive existing_server_detected during TIME_WAIT after stop_server.
    let existing_server_detected =
        !running && !port_available && is_server_responsive(server_port()).await;
    Ok(ServerStatus {
        running,
        port: server_port(),
        port_available,
        manages_local_server: true,
        existing_server_detected,
        auth_token: Some(state.token.clone()),
    })
}

#[cfg(not(desktop))]
#[tauri::command]
fn get_server_status() -> ServerStatus {
    ServerStatus {
        running: false,
        port: server_port(),
        port_available: false,
        manages_local_server: false,
        existing_server_detected: false,
        auth_token: None,
    }
}

#[cfg(desktop)]
#[tauri::command]
fn stop_server(state: tauri::State<'_, ServerProcess>) -> Result<(), String> {
    let mut guard = state
        .child
        .lock()
        .map_err(|e| format!("Lock error: {}", e))?;
    if let Some(child) = guard.take() {
        log::info!("Stopping gptme-server via IPC command");
        stop_sidecar(child, SIDECAR_STOP_GRACE)?;
        // Synchronously clear owns_port so cleanup_server_process doesn't
        // call kill_server_on_port(5700) after a user-initiated stop, which
        // could kill an unrelated process that bound to the port afterward.
        state.owns_port.store(false, Ordering::Relaxed);
        log::info!("gptme-server stopped successfully");
        Ok(())
    } else {
        Err("No server process running".to_string())
    }
}

#[cfg(not(desktop))]
#[tauri::command]
fn stop_server() -> Result<(), String> {
    Err(LOCAL_SERVER_UNSUPPORTED.to_string())
}

#[cfg(desktop)]
#[tauri::command]
async fn start_server(state: tauri::State<'_, ServerProcess>) -> Result<u16, String> {
    {
        let guard = state
            .child
            .lock()
            .map_err(|e| format!("Lock error: {}", e))?;
        if guard.is_some() {
            return Err("Server is already running".to_string());
        }
    }

    let app = state
        .app_handle
        .lock()
        .map_err(|e| format!("Lock error: {}", e))?
        .clone()
        .ok_or_else(|| "ServerProcess.app_handle not set".to_string())?;
    spawn_server_sidecar(
        &app,
        state.child.clone(),
        state.owns_port.clone(),
        &state.token,
        None,
    )
    .await?;
    Ok(server_port())
}

#[cfg(not(desktop))]
#[tauri::command]
async fn start_server() -> Result<u16, String> {
    Err(LOCAL_SERVER_UNSUPPORTED.to_string())
}

#[cfg(desktop)]
fn desktop_cors_origin() -> &'static str {
    // A debug build normally loads the Vite dev server, but E2E and other
    // custom-protocol debug builds load the embedded frontend instead. Allow
    // both sets of origins so the Rust build profile does not decide which
    // frontend can reach its managed sidecar.
    //
    // Webview origin differs per platform and Tauri version:
    //   - WKWebView (macOS) / WebKitGTK (Linux) send tauri://localhost
    //   - WebView2 (Windows) sends http://tauri.localhost
    //     (and historically https://tauri.localhost)
    // gptme-server accepts a comma-separated list, so allow all known origins
    // and let the running webview match whichever it sends.
    // See: gptme/gptme#2226
    "http://localhost:5701,tauri://localhost,http://tauri.localhost,https://tauri.localhost"
}

#[cfg(desktop)]
async fn spawn_server_sidecar(
    app: &tauri::AppHandle,
    state_arc: Arc<Mutex<Option<CommandChild>>>,
    owns_port: Arc<AtomicBool>,
    token: &str,
    lan_ip: Option<&str>,
) -> Result<(), String> {
    if !is_port_available(server_port()) {
        // Port is occupied — probe whether we can actually use the server there.
        // A bare TCP connect isn't enough: a leftover auth-gated gptme-server
        // accepts connections but 401s every API call, leaving the app silently
        // degraded (gptme/gptme#2457, finding F2). Only reuse a server we can
        // actually talk to.
        match probe_server(server_port()).await {
            ServerProbe::Usable => {
                // Common crash-recovery case: the gptme-server sidecar outlived
                // the Tauri process and is still serving. Reuse it silently
                // rather than showing a blocking error dialog.
                log::info!(
                    "Port {} is occupied and a usable server is responding — \
                     reusing existing gptme-server (likely a leftover from a previous session)",
                    server_port()
                );
                // Mark that we own (reuse) this port so cleanup_server_process
                // knows it should kill it on exit.
                owns_port.store(true, Ordering::Relaxed);
                return Ok(());
            }
            ServerProbe::AuthRequired => {
                // Responsive but rejects us as unauthenticated. Reusing it would
                // 401 every request; do NOT set owns_port (we didn't start it).
                log::warn!(
                    "Port {} is occupied by a gptme-server that requires authentication \
                     this app doesn't have — refusing to reuse it",
                    server_port()
                );
                return Err(format!(
                    "Another gptme-server is already running on port {} and requires \
                     authentication this app doesn't have. Stop that server (or restart \
                     it without a token) and try again.",
                    server_port()
                ));
            }
            ServerProbe::Unreachable => {
                // Port is occupied by a non-responsive / non-HTTP foreign process —
                // do NOT set owns_port; cleanup must not kill a process we never started.
                return Err(format!("Port {} is already in use", server_port()));
            }
        }
    }

    let cors_origin = desktop_cors_origin();
    log::info!(
        "Starting gptme-server on port {} with CORS origin: {}",
        server_port(),
        cors_origin
    );

    // --watch-pid: belt-and-suspenders backup for cleanup_server_process.
    // On macOS, Cmd+Q can terminate the Tauri process before our pkill/child.kill()
    // syscalls finish (gptme/gptme#2260). The PyInstaller bootloader (the direct
    // parent of the Python gptme-server process) survives reparenting to launchd,
    // so watching getppid() from inside the Python child is insufficient — it
    // still sees the bootloader. Pass the Tauri PID explicitly so the server
    // self-terminates when Tauri itself disappears.
    let tauri_pid = std::process::id().to_string();
    let port_str = server_port().to_string();
    let mut args: Vec<String> = vec![
        "--cors-origin".to_string(),
        cors_origin.to_string(),
        "--port".to_string(),
        port_str,
        "--watch-pid".to_string(),
        tauri_pid,
    ];
    if let Some(ip) = lan_ip {
        // Expose the server on the LAN. gptme-server runs with bearer auth
        // (SERVER_TOKEN_ENV), so Host-header validation is disabled and the
        // token gates access; --allowed-hosts is defense in depth.
        args.push("--host".to_string());
        args.push("0.0.0.0".to_string());
        args.push("--allowed-hosts".to_string());
        args.push(ip.to_string());
        log::warn!("gptme-server exposed on LAN via {ip} (bearer-token protected)");
    }
    let sidecar_command = app
        .shell()
        .sidecar("gptme-server")
        .map_err(|e| format!("Sidecar error: {}", e))?
        .args(&args)
        .env(SERVER_TOKEN_ENV, token);

    let (mut rx, child) = sidecar_command
        .spawn()
        .map_err(|e| format!("Spawn error: {}", e))?;

    log::info!(
        "gptme-server started successfully with PID: {}",
        child.pid()
    );

    let watched_pid = child.pid();
    {
        let mut guard = state_arc.lock().map_err(|e| format!("Lock error: {}", e))?;
        *guard = Some(child);
    }
    owns_port.store(true, Ordering::Relaxed);

    // Resolve the crash log path once here (before the async task moves `app`).
    let crash_log_path = app
        .path()
        .app_config_dir()
        .ok()
        .map(|d| d.join("crash-log.jsonl"));

    // Ring buffer for the last 10 stderr lines — written to the crash log on
    // unexpected sidecar exit so the developer has immediate context.
    let stderr_buf: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let stderr_buf_for_task = stderr_buf.clone();

    let state_for_output = state_arc.clone();
    let owns_port_for_output = owns_port.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                tauri_plugin_shell::process::CommandEvent::Stdout(data) => {
                    let output = String::from_utf8_lossy(&data);
                    for line in output.lines() {
                        if !line.trim().is_empty() {
                            log::info!("[gptme-server] {}", line.trim());
                        }
                    }
                }
                tauri_plugin_shell::process::CommandEvent::Stderr(data) => {
                    let output = String::from_utf8_lossy(&data);
                    for line in output.lines() {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            log::warn!("[gptme-server] {}", trimmed);
                            // Buffer last 10 lines for crash log context.
                            if let Ok(mut buf) = stderr_buf_for_task.lock() {
                                buf.push_back(trimmed.to_string());
                                if buf.len() > 10 {
                                    buf.pop_front();
                                }
                            }
                        }
                    }
                }
                tauri_plugin_shell::process::CommandEvent::Error(error) => {
                    log::error!("[gptme-server] Process error: {}", error);
                }
                tauri_plugin_shell::process::CommandEvent::Terminated(payload) => {
                    log::warn!(
                        "[gptme-server] Process terminated with code: {:?}",
                        payload.code
                    );
                    // Only clear the slot if it still holds OUR child. A LAN
                    // rebind may already have stored a replacement sidecar by
                    // the time the old server's Terminated event arrives —
                    // blindly clearing would orphan the new child handle.
                    // The slot still holding OUR pid also means nobody asked for
                    // this exit: stop_server() and cleanup_server_process() both
                    // take() the child before killing it, so a deliberate stop
                    // finds the slot empty (or replaced) here.
                    let mut unexpected_exit = false;
                    if let Ok(mut guard) = state_for_output.lock() {
                        match guard.as_ref() {
                            Some(current) if current.pid() == watched_pid => {
                                unexpected_exit = true;
                                *guard = None;
                            }
                            Some(_) => {
                                log::info!(
                                    "[gptme-server] Old sidecar ({watched_pid}) terminated \
                                     after a replacement was already started; keeping the \
                                     replacement's child handle"
                                );
                            }
                            None => {}
                        }
                    }
                    // PyInstaller onefile bundles use a launcher process that
                    // spawns the actual Python interpreter as a child. When the
                    // launcher dies (cleanly or via SIGKILL), the Python child
                    // can survive — reparented to init — and keep port 5700
                    // bound until something explicitly kills it.  Verify the
                    // port is actually free before declaring the server gone;
                    // otherwise leave owns_port=true so cleanup_server_process
                    // catches the orphan on app exit (#2260).
                    if is_port_available(server_port()) {
                        owns_port_for_output.store(false, Ordering::Relaxed);
                    } else {
                        log::warn!(
                            "[gptme-server] Sidecar exited but port {} still in use — \
                             likely an orphaned subprocess; deferring port cleanup to app exit",
                            server_port()
                        );
                    }
                    // Local crash record for unexpected exits only (non-zero or
                    // signal kill while the app still tracked the child).
                    let is_crash = payload.code.map(|c| c != 0).unwrap_or(true);
                    if unexpected_exit && is_crash {
                        if let Some(ref path) = crash_log_path {
                            let stderr_tail = stderr_buf
                                .lock()
                                .ok()
                                .map(|b| b.iter().cloned().collect::<Vec<_>>().join("\n"))
                                .unwrap_or_default();
                            write_crash_log(path, payload.code, &stderr_tail);
                        }
                    }
                    break;
                }
                _ => {}
            }
        }
    });

    Ok(())
}

/// Append one JSONL entry to `crash-log.jsonl` in the app config directory
/// (`app_config_dir()`, e.g. `~/.config/org.gptme.tauri/` on Linux) when the
/// sidecar exits unexpectedly. The file stays on the user's machine; nothing
/// reads it automatically or sends it anywhere. Deleting it clears recorded history.
#[cfg(desktop)]
fn write_crash_log(crash_log_path: &std::path::Path, exit_code: Option<i32>, stderr_tail: &str) {
    use std::io::Write;
    if let Some(dir) = crash_log_path.parent() {
        if let Err(e) = std::fs::create_dir_all(dir) {
            log::warn!("Could not create crash log dir {}: {}", dir.display(), e);
            return;
        }
    }
    let entry = serde_json::json!({
        "timestamp": chrono::Utc::now().to_rfc3339(),
        "exit_code": exit_code,
        "stderr_tail": stderr_tail,
        "platform": std::env::consts::OS,
        "app_version": env!("CARGO_PKG_VERSION"),
    });
    let result = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(crash_log_path)
        .and_then(|mut f| writeln!(f, "{}", entry));
    match result {
        Ok(()) => log::info!("Crash log written to {}", crash_log_path.display()),
        Err(e) => log::warn!(
            "Failed to write crash log {}: {}",
            crash_log_path.display(),
            e
        ),
    }
}

fn extract_auth_code(url: &url::Url) -> Option<String> {
    url.query_pairs()
        .find(|(key, _)| key == "code")
        .map(|(_, value)| value.to_string())
        .filter(|code| !code.is_empty())
}

/// JS that `window.eval` runs to hand an OAuth code to the webui.
///
/// `code` is JSON-encoded so it is a safe JS string literal (quotes, backslashes,
/// control chars cannot break out). `encodeURIComponent` then puts it in the URL
/// hash so `URLSearchParams` on the frontend recovers the original characters,
/// including base64url `-_=+/` that the previous alphanumeric-only filter
/// silently stripped.
fn auth_code_injection_js(code: &str) -> String {
    let json_code = serde_json::to_string(&code).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "window.location.hash = '#code=' + encodeURIComponent({}); window.location.reload();",
        json_code
    )
}

fn handle_deep_link_urls(app: &tauri::AppHandle, urls: Vec<url::Url>) {
    for url in &urls {
        log::info!("Deep link received: {}", redact::url(url));

        if let Some(code) = extract_auth_code(url) {
            log::info!("Auth code extracted from deep link, injecting into webview");

            if let Some(window) = app.get_webview_window("main") {
                if let Err(e) = window.eval(auth_code_injection_js(&code)) {
                    log::error!("Failed to inject auth code into webview: {}", e);
                }
            }
        }
    }
}

/// Tracks whether the web UI currently has a turn or command running, so
/// closing the desktop window can ask for confirmation before stopping it.
#[derive(Default)]
struct ActiveWorkState {
    running: Arc<AtomicBool>,
    force_close: Arc<AtomicBool>,
    /// The question is open; another click on the close button must not ask again.
    asking: Arc<AtomicBool>,
}

#[tauri::command]
fn set_work_running(running: bool, state: tauri::State<'_, ActiveWorkState>) {
    state.running.store(running, Ordering::Relaxed);
}

/// Route webview downloads to a durable, user-visible destination and report
/// the real outcome back to the frontend.
///
/// wry/WebKit hands the handler a full destination path (old default directory
/// plus the suggested filename). We keep only the filename, resolve it inside
/// the OS Downloads directory, and fail the request if that directory cannot be
/// used rather than falling back to the process working directory.
fn handle_download<R: tauri::Runtime>(
    webview: &tauri::Webview<R>,
    event: tauri::webview::DownloadEvent<'_>,
) -> bool {
    match event {
        tauri::webview::DownloadEvent::Requested { url, destination } => {
            let url = url.to_string();
            let resolved = webview
                .app_handle()
                .path()
                .download_dir()
                .map_err(|error| format!("could not resolve the Downloads directory: {error}"))
                .and_then(|dir| downloads::claim_destination(&dir, destination, &url));

            match resolved {
                Ok(path) => {
                    log::info!("Saving download {url} to {}", path.display());
                    *destination = path;
                    true
                }
                Err(error) => {
                    log::error!("Cannot resolve download destination for {url}: {error}");
                    let _ = webview.emit(
                        downloads::DOWNLOAD_FINISHED_EVENT,
                        downloads::DownloadFinishedPayload {
                            url,
                            path: None,
                            success: false,
                            error: Some(error),
                        },
                    );
                    false
                }
            }
        }
        tauri::webview::DownloadEvent::Finished { url, path, success } => {
            // macOS reports no path, so release by URL rather than by path.
            downloads::release_destination(url.as_ref());
            let path = path.map(|path| path.to_string_lossy().into_owned());
            log::info!("Download finished: url={url} success={success} path={path:?}");
            let _ = webview.emit(
                downloads::DOWNLOAD_FINISHED_EVENT,
                downloads::DownloadFinishedPayload {
                    url: url.to_string(),
                    path,
                    success,
                    error: (!success).then(|| "the download did not complete".to_string()),
                },
            );
            true
        }
        _ => true,
    }
}

#[cfg(desktop)]
fn show_port_conflict_dialog(app: &tauri::AppHandle, message: String) {
    MessageDialogBuilder::new(app.dialog().clone(), "Port Conflict", message)
        .kind(MessageDialogKind::Error)
        .buttons(MessageDialogButtons::Ok)
        .show(|_result| {});
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let mut builder = tauri::Builder::default();

    #[cfg(desktop)]
    {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            log::info!("Single-instance callback: argv={:?}", redact::args(&argv));

            let urls: Vec<url::Url> = argv
                .iter()
                .filter_map(|arg| url::Url::parse(arg).ok())
                .filter(|url| url.scheme() == "gptme")
                .collect();

            if !urls.is_empty() {
                handle_deep_link_urls(app, urls);
            }

            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_focus();
            }
        }));
    }

    builder = builder
        .plugin(
            tauri_plugin_log::Builder::new()
                .targets([
                    Target::new(TargetKind::Stdout),
                    Target::new(TargetKind::LogDir {
                        file_name: Some("gptme".to_string()),
                    }),
                ])
                .level(log::LevelFilter::Info)
                .build(),
        )
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_notification::init());

    #[cfg(desktop)]
    {
        builder = builder.plugin(tauri_plugin_shell::init());
        builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
        builder = builder.plugin(
            tauri_plugin_window_state::Builder::new()
                .with_state_flags(updater::window_state_flags())
                .build(),
        );
    }

    builder
        .invoke_handler(tauri::generate_handler![
            get_server_status,
            computer_permissions::request_computer_permission,
            start_server,
            stop_server,
            enable_lan_access,
            disable_lan_access,
            get_lan_access_status,
            set_work_running,
            updater::get_app_version,
            updater::get_update_status,
            updater::check_for_update,
            updater::install_update,
            updater::restart_app,
        ])
        .setup(|app| {
            private_dirs::make_private(app.handle());
            log::info!("Starting gptme application");

            // Build the config-defined main window here instead of letting
            // Tauri auto-create it. Tauri builds `create: true` windows before
            // this setup hook runs, which leaves no way to attach on_download.
            let window_config = app
                .config()
                .app
                .windows
                .iter()
                .find(|window| window.label == "main")
                .cloned()
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "tauri.conf.json must define a window labelled \"main\"",
                    )
                })?;
            let window = tauri::WebviewWindowBuilder::from_config(app.handle(), &window_config)?
                .on_download(|webview, event| handle_download(&webview, event))
                .build()?;
            // The colours of the boot screen in webui/index.html, until it is loaded.
            let background = match window.theme() {
                Ok(tauri::Theme::Dark) => tauri::window::Color(0x12, 0x12, 0x12, 0xff),
                _ => tauri::window::Color(0xff, 0xff, 0xff, 0xff),
            };
            if let Err(e) = window.set_background_color(Some(background)) {
                log::warn!("Could not set the window background: {}", e);
            }
            #[cfg(target_os = "macos")]
            if let Err(e) = macos_quit::quit_by_closing_the_window(app.handle()) {
                log::warn!("Could not replace the Quit menu item: {}", e);
            }

            #[cfg(desktop)]
            if cfg!(any(debug_assertions, target_os = "linux")) {
                // AppImages need runtime registration even in release builds.
                if let Err(e) = app.deep_link().register_all() {
                    log::warn!("Failed to register deep-link schemes: {}", e);
                } else {
                    log::info!("Deep-link scheme 'gptme://' registered");
                }
                // Also after an error: the plugin writes the entry before the
                // steps that can fail.
                #[cfg(target_os = "linux")]
                if let Err(e) = deep_link_handler::unquote(app.handle()) {
                    log::warn!("Failed to simplify the deep-link handler: {}", e);
                }
            }

            if let Ok(Some(urls)) = app.deep_link().get_current() {
                handle_deep_link_urls(app.handle(), urls);
            }

            let handle = app.handle().clone();
            app.deep_link().on_open_url(move |event| {
                let urls = event.urls();
                handle_deep_link_urls(&handle, urls);
            });

            // LAN state must be managed on all platforms so commands can extract it
            // (even though enable_lan_access returns an error on non-desktop).
            // Pick the port before anything reads it, so the web UI is told the
            // right one. Only when the default port is taken, and then for at most
            // two probe requests of 750 ms each (`probe_server`).
            #[cfg(desktop)]
            {
                let port = tauri::async_runtime::block_on(resolve_server_port(
                    server_port(),
                    explicit_server_port().is_some(),
                ));
                CHOSEN_SERVER_PORT.store(port, Ordering::Relaxed);
            }
            app.manage(LanAccess::new(server_port()));
            app.manage(updater::UpdaterState::new());
            app.manage(ActiveWorkState::default());
            #[cfg(not(desktop))]
            app.manage(ServerProcess);

            #[cfg(desktop)]
            {
                // List them before the server below starts and unpacks its own.
                let mei_dirs = mei_cleanup::find_mei_dirs();
                std::thread::spawn(move || {
                    let removed =
                        mei_cleanup::remove_unused(mei_dirs, mei_cleanup::is_mei_dir_in_use);
                    if removed > 0 {
                        log::info!("Cleaned up {} stale gptme _MEI folder(s)", removed);
                    }
                });
            }

            #[cfg(desktop)]
            {
                let child_handle: Arc<Mutex<Option<CommandChild>>> = Arc::new(Mutex::new(None));
                let owns_port: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
                let token = generate_server_token();
                app.manage(ServerProcess {
                    child: child_handle.clone(),
                    owns_port: owns_port.clone(),
                    token: token.clone(),
                    app_handle: Arc::new(Mutex::new(Some(app.handle().clone()))),
                });

                let app_handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) =
                        spawn_server_sidecar(&app_handle, child_handle, owns_port, &token, None)
                            .await
                    {
                        log::error!("Failed to start gptme-server: {}", err);
                        if err.contains("already in use") {
                            show_port_conflict_dialog(
                                &app_handle,
                                format!(
                                    "Cannot start gptme-server because port {} is already in use.\n\n\
                                     This usually means another gptme-server instance is already running.\n\n\
                                     Please stop the existing gptme-server process and restart this application.",
                                    server_port()
                                ),
                            );
                        } else if err.contains("requires authentication") {
                            show_port_conflict_dialog(
                                &app_handle,
                                format!(
                                    "Cannot start gptme-server because port {} is occupied by another \
                                     gptme-server that requires authentication this app doesn't have.\n\n\
                                     Stop that server (or restart it without a token) and restart this application.",
                                    server_port()
                                ),
                            );
                        }
                    }
                });
            }

            #[cfg(desktop)]
            {
                let update_handle = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    updater::check_for_updates_background(update_handle).await;
                });
            }

            Ok(())
        })
        .on_window_event(|window, event| {
            #[cfg(desktop)]
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                let app = window.app_handle();
                if let Some(work) = app.try_state::<ActiveWorkState>() {
                    let is_running = work.running.load(Ordering::Relaxed);
                    let forced = work.force_close.load(Ordering::Relaxed);
                    if is_running && !forced {
                        api.prevent_close();
                        if work.asking.swap(true, Ordering::Relaxed) {
                            return;
                        }
                        let asking_flag = work.asking.clone();
                        let win = window.clone();
                        let force_flag = work.force_close.clone();
                        let running_flag = work.running.clone();
                        MessageDialogBuilder::new(
                            app.dialog().clone(),
                            "gptme is still running",
                            "A command or response is still running. Closing now will stop it.",
                        )
                        .kind(MessageDialogKind::Warning)
                        .buttons(MessageDialogButtons::OkCancelCustom(
                            "Stop and close".to_string(),
                            "Keep running".to_string(),
                        ))
                        .show(move |stop_and_close| {
                            asking_flag.store(false, Ordering::Relaxed);
                            if stop_and_close {
                                force_flag.store(true, Ordering::Relaxed);
                                running_flag.store(false, Ordering::Relaxed);
                                cleanup_server_process(win.app_handle());
                                let _ = win.close();
                            }
                        });
                        return;
                    }
                }
                log::info!("Window close requested, cleaning up gptme-server...");
                cleanup_server_process(app);
                updater::install_staged_on_close(app);
            }

            #[cfg(not(desktop))]
            let _ = (window, event);
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| {
            // cleanup_server_process is idempotent (owns_port flag gates all
            // work), so calling it from multiple paths is safe.
            //
            // Two paths need coverage:
            //
            // 1. ExitRequested — fires when all windows are destroyed through
            //    the normal tao event loop (e.g. last window closed via Cmd+W).
            //    Run cleanup synchronously and let the exit proceed; do NOT
            //    call prevent_exit() + exit(0), which creates an infinite loop
            //    (exit(0) → RequestExit → ExitRequested → exit(0) → …).
            //
            // 2. RunEvent::Exit (LoopDestroyed) — fires on macOS dock-quit, and
            //    on Cmd+Q if macos_quit could not take it over. tao does NOT
            //    implement applicationShouldTerminate:, so macOS calls
            //    applicationWillTerminate: → AppState::exit() →
            //    Event::LoopDestroyed → RunEvent::Exit directly, bypassing
            //    ExitRequested entirely.  This was the root cause of #2260
            //    surviving every previous fix: the cleanup code never ran.
            #[cfg(desktop)]
            match event {
                tauri::RunEvent::ExitRequested { .. } => {
                    log::info!("Exit requested, cleaning up gptme-server...");
                    cleanup_server_process(app_handle);
                }
                tauri::RunEvent::Exit => {
                    log::info!("App exiting (LoopDestroyed / Cmd+Q), cleaning up gptme-server...");
                    cleanup_server_process(app_handle);
                }
                _ => {}
            }
            #[cfg(not(desktop))]
            let _ = (app_handle, event);
        });
}

#[cfg(desktop)]
fn cleanup_server_process(app: &tauri::AppHandle) {
    // Pre-setup state may not be registered yet (e.g. very early exit).
    let state = match app.try_state::<ServerProcess>() {
        Some(s) => s,
        None => return,
    };

    // Snapshot ownership before we start mutating state — kill_server_on_port
    // must run unconditionally below if we own the port, regardless of whether
    // we have a tracked child handle.
    let owns_port_at_entry = state.owns_port.load(Ordering::Relaxed);

    let arc = state.child.clone();
    let mut guard = match arc.lock() {
        Ok(g) => g,
        Err(_) => {
            log::error!("Failed to acquire lock on server process");
            return;
        }
    };
    if let Some(child) = guard.take() {
        let pid = child.pid();
        log::info!("Terminating gptme-server process (PID {})...", pid);
        match stop_sidecar(child, SIDECAR_STOP_GRACE) {
            Ok(_) => log::info!("gptme-server process (PID {}) terminated", pid),
            Err(e) => log::error!("Failed to terminate gptme-server (PID {}): {}", pid, e),
        }
    }

    // Always run port cleanup when we own the port.  This catches:
    //   1. PyInstaller onefile orphans — the launcher's Python child survives
    //      child.kill() and gets reparented to init, still holding port 5700.
    //      pkill -P only kills processes whose PARENT matches at the moment
    //      it runs; the orphan reparented to init slips past that check.
    //   2. The reuse path (#2258) where no CommandChild handle was tracked,
    //      so the `if let Some(child)` branch above didn't fire.
    //   3. Any leftover server process holding the port for any other reason.
    // Skipped only when we never owned the port (e.g. startup failed against
    // a non-responsive foreign process — owns_port stays false in that case),
    // so this branch will not kill unrelated foreign processes.
    if owns_port_at_entry {
        log::info!(
            "Cleaning up any remaining process on port {}...",
            server_port()
        );
        kill_server_on_port(server_port(), Some(&state.token));
        state.owns_port.store(false, Ordering::Relaxed);
    }
}

/// How long a stopped sidecar gets to exit after SIGTERM before it is killed.
/// The server normally exits well within this; the wait only runs out for a
/// server that hangs on shutdown.
#[cfg(desktop)]
const SIDECAR_STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(2);

/// Stop the gptme-server sidecar: ask it to exit, and kill it if it has not
/// exited within `grace`.
///
/// The sidecar is a PyInstaller onefile binary: a bootloader that unpacks the
/// bundle into a `/tmp/_MEI*` folder (~87 MB) and runs Python as its child.
/// The bootloader removes that folder only when it exits normally. On SIGTERM
/// it forwards the signal to the Python child, waits for it, cleans up and
/// exits; SIGKILL leaves the folder behind on every quit (gptme/gptme#7196).
#[cfg(desktop)]
pub(crate) fn stop_sidecar(child: CommandChild, grace: std::time::Duration) -> Result<(), String> {
    let pid = child.pid();
    if terminate_gracefully(pid, grace) {
        log::info!("gptme-server (PID {}) exited after SIGTERM", pid);
        return Ok(());
    }
    // Kill child processes first (e.g. the Python child of the PyInstaller
    // onefile launcher). child.kill() only sends SIGKILL to the direct child;
    // without this step, subprocesses become orphans that keep port 5700
    // occupied (#2260).
    kill_subprocesses(pid);
    child.kill().map_err(|e| format!("Kill error: {}", e))
}

/// Send SIGTERM to `pid` and wait up to `grace` for it to exit. Returns true
/// once the process is gone, false if it could not be signalled or is still
/// running when the time is up.
///
/// "Gone" relies on the process being reaped: the shell plugin waits on every
/// child it spawned, so `kill -0` fails as soon as the sidecar has exited.
#[cfg(unix)]
fn terminate_gracefully(pid: u32, grace: std::time::Duration) -> bool {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let pid = pid.to_string();
    let signal = |sig: &str| {
        Command::new("kill")
            .args([sig, &pid])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
    };
    if !signal("-TERM").unwrap_or(false) {
        return false;
    }
    let deadline = Instant::now() + grace;
    loop {
        // If `kill` itself cannot run, treat the process as alive so the
        // caller falls back to SIGKILL rather than assuming it exited.
        if !signal("-0").unwrap_or(true) {
            return true;
        }
        if Instant::now() >= deadline {
            log::warn!(
                "gptme-server (PID {}) still running {:?} after SIGTERM; killing it",
                pid,
                grace
            );
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Windows has no SIGTERM to forward; keep the existing forced stop there.
#[cfg(not(unix))]
fn terminate_gracefully(_pid: u32, _grace: std::time::Duration) -> bool {
    false
}

// Kill all direct children of `pid` (e.g. uvicorn workers).  The parent is
// killed separately via CommandChild::kill() so we don't need /T here.
#[cfg(unix)]
pub(crate) fn kill_subprocesses(pid: u32) {
    let _ = std::process::Command::new("pkill")
        .args(["-9", "-P", &pid.to_string()])
        .status();
}

#[cfg(windows)]
pub(crate) fn kill_subprocesses(pid: u32) {
    // taskkill /T kills the whole process tree including the root; that's fine
    // here because we call this before child.kill(), so the parent gets a
    // second kill attempt which is harmless.
    let _ = std::process::Command::new("taskkill")
        .args(["/F", "/T", "/PID", &pid.to_string()])
        .status();
}

// Kill whatever is listening on `port` — defensive cleanup that runs on every
// app exit when we own the port.  Catches three cases:
//   - PyInstaller onefile orphan: launcher dies, Python child reparented to init
//   - Reuse path (#2258): no CommandChild was tracked
//   - Subprocess survival: pkill -P missed children for any reason
#[cfg(unix)]
pub(crate) fn kill_server_on_port(port: u16, token: Option<&str>) {
    // -sTCP:LISTEN restricts output to the process actually listening on the
    // port, excluding established client connections (e.g. the Tauri WebView).
    // my_pid guard is belt-and-suspenders in case lsof returns our own PID.
    let my_pid = std::process::id();
    let output = match std::process::Command::new("lsof")
        .args(["-ti", &format!(":{}", port), "-sTCP:LISTEN"])
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            log::warn!(
                "lsof unavailable, cannot kill orphan server on port {}: {}",
                port,
                e
            );
            return;
        }
    };
    for pid_str in String::from_utf8_lossy(&output.stdout).split_whitespace() {
        if let Ok(pid) = pid_str.parse::<u32>() {
            if pid == my_pid {
                log::debug!("Skipping self (PID {}) in port {} cleanup", pid, port);
                continue;
            }
            // Identity is re-checked immediately before the kill: between the
            // caller's check and this point the gptme-server may have died and
            // an unrelated process taken the port (TOCTOU). Never kill a
            // process we cannot identify as a gptme-server.
            if !pid_is_gptme_server(pid, token) {
                log::info!(
                    "PID {} on port {} is not a gptme-server; refusing to kill it",
                    pid,
                    port
                );
                continue;
            }
            log::info!("Killing orphan gptme-server PID {} on port {}", pid, port);
            kill_subprocesses(pid);
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status();
        }
    }
}

#[cfg(windows)]
pub(crate) fn kill_server_on_port(port: u16, token: Option<&str>) {
    // netstat -ano columns: Proto  LocalAddress  ForeignAddress  State  PID
    // Match the local-address field (col[1]) exactly so ":5700" does not
    // accidentally match ":57001" via substring search.
    let output = match std::process::Command::new("netstat")
        .args(["-ano"])
        .output()
    {
        Ok(o) => o,
        Err(_) => return,
    };
    let port_suffix = format!(":{}", port);
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if !line.contains("LISTENING") {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        // col[1] is the local address, e.g. "0.0.0.0:5700" or "[::]:5700"
        let local_addr = cols.get(1).copied().unwrap_or("");
        if !local_addr.ends_with(&port_suffix) {
            continue;
        }
        if let Some(pid_str) = cols.last() {
            if let Ok(pid) = pid_str.parse::<u32>() {
                if pid == std::process::id() {
                    log::debug!("Skipping self (PID {}) in port {} cleanup", pid, port);
                    continue;
                }
                // Identity re-check immediately before the kill (TOCTOU guard,
                // same as the unix variant): only kill a verified gptme-server.
                if !pid_is_gptme_server(pid, token) {
                    log::info!(
                        "PID {} on port {} is not a gptme-server; refusing to kill it",
                        pid,
                        port
                    );
                    continue;
                }
            } else {
                log::warn!(
                    "Unparseable PID {:?} on port {}; not killing it",
                    pid_str,
                    port
                );
                continue;
            }
            log::info!(
                "Killing orphan gptme-server PID {} on port {}",
                pid_str,
                port
            );
            let _ = std::process::Command::new("taskkill")
                .args(["/F", "/T", "/PID", pid_str])
                .status();
        }
    }
}

// Stub for platforms that are neither unix nor windows (shouldn't happen for desktop targets).
#[cfg(not(any(unix, windows)))]
pub(crate) fn kill_subprocesses(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
pub(crate) fn kill_server_on_port(_port: u16, _token: Option<&str>) {}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(desktop)]
    use tauri::test::{assert_ipc_response, get_ipc_response, mock_builder, MockRuntime};
    #[cfg(desktop)]
    use tauri::Manager;
    #[cfg(desktop)]
    use tauri_plugin_shell::ShellExt;

    #[cfg(desktop)]
    #[test]
    fn write_crash_log_appends_jsonl_entries() {
        let dir = std::env::temp_dir().join(format!(
            "gptme-crash-log-test-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        let path = dir.join("nested").join("crash-log.jsonl");
        write_crash_log(&path, Some(1), "boom\ntrace");
        write_crash_log(&path, None, "");
        let content = std::fs::read_to_string(&path).expect("crash log written");
        let lines: Vec<serde_json::Value> = content
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid JSON line"))
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["exit_code"], 1);
        assert_eq!(lines[0]["stderr_tail"], "boom\ntrace");
        assert!(lines[1]["exit_code"].is_null());
        for k in ["timestamp", "platform", "app_version"] {
            assert!(lines[0].get(k).is_some(), "missing {k}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(desktop)]
    fn build_test_app() -> tauri::App<MockRuntime> {
        let app = mock_builder()
            .plugin(tauri_plugin_shell::init())
            .manage(ServerProcess {
                child: Arc::new(Mutex::new(None)),
                owns_port: Arc::new(AtomicBool::new(false)),
                token: "test-tauri-server-token".to_string(),
                // app_handle left as None: no test calls start_server
                // in a way that reads it (all tests seed first, causing
                // start_server to return early).  A future test that
                // actually starts a server via IPC will need a
                // runtime-generic ServerProcess instead.
                app_handle: Arc::new(Mutex::new(None)),
            })
            .manage(LanAccess::new(server_port()))
            .invoke_handler(tauri::generate_handler![
                get_server_status,
                start_server,
                stop_server,
                enable_lan_access,
                disable_lan_access,
                get_lan_access_status,
            ])
            .build(tauri::test::mock_context(tauri::test::noop_assets()))
            .unwrap();
        app
    }

    #[cfg(desktop)]
    fn build_test_webview(app: &tauri::App<MockRuntime>) -> tauri::WebviewWindow<MockRuntime> {
        tauri::WebviewWindowBuilder::new(app, "main", Default::default())
            .build()
            .unwrap()
    }

    #[cfg(desktop)]
    fn test_invoke_request(cmd: &str) -> tauri::webview::InvokeRequest {
        tauri::webview::InvokeRequest {
            cmd: cmd.into(),
            callback: tauri::ipc::CallbackFn(0),
            error: tauri::ipc::CallbackFn(1),
            // tauri 2.12 added an `|| !is_local` branch to the ACL bypass.
            // On Linux/macOS the tauri protocol is `tauri://`, so
            // `http://tauri.localhost` is not considered local and the ACL
            // enforces capabilities even when no app manifest is present.
            // Use the platform-correct URL so the bypass still fires.
            url: if cfg!(any(windows, target_os = "android")) {
                "http://tauri.localhost"
            } else {
                "tauri://localhost"
            }
            .parse()
            .unwrap(),
            body: tauri::ipc::InvokeBody::default(),
            headers: Default::default(),
            invoke_key: tauri::test::INVOKE_KEY.to_string(),
        }
    }

    #[cfg(desktop)]
    fn invoke_server_status(webview: &tauri::WebviewWindow<MockRuntime>) -> ServerStatus {
        get_ipc_response(webview, test_invoke_request("get_server_status"))
            .unwrap()
            .deserialize()
            .unwrap()
    }

    #[cfg(desktop)]
    type TestCommandReceiver =
        tauri::async_runtime::Receiver<tauri_plugin_shell::process::CommandEvent>;

    #[cfg(desktop)]
    struct SeededServer {
        // Keep the shell event channel alive until the test finishes so the
        // plugin can still deliver the child termination event when we stop it.
        _events: TestCommandReceiver,
    }

    #[cfg(desktop)]
    fn spawn_seeded_server_child(
        app: &tauri::App<MockRuntime>,
    ) -> (
        TestCommandReceiver,
        tauri_plugin_shell::process::CommandChild,
    ) {
        #[cfg(unix)]
        {
            return app.shell().command("sleep").args(["60"]).spawn().unwrap();
        }
        #[cfg(windows)]
        {
            return app
                .shell()
                .command("powershell")
                .args(["-Command", "Start-Sleep -Seconds 60"])
                .spawn()
                .unwrap();
        }
        #[cfg(not(any(unix, windows)))]
        {
            panic!("seed_running_server requires unix or windows desktop targets");
        }
    }

    #[cfg(desktop)]
    fn seed_running_server(app: &tauri::App<MockRuntime>) -> SeededServer {
        let (events, child) = spawn_seeded_server_child(app);
        let state = app.state::<ServerProcess>();
        *state.child.lock().unwrap() = Some(child);
        state.owns_port.store(true, Ordering::Relaxed);
        SeededServer { _events: events }
    }

    #[test]
    #[cfg(desktop)]
    fn test_is_port_available_on_unused_port() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        assert!(is_port_available(port));
    }

    #[test]
    #[cfg(desktop)]
    fn test_is_port_available_on_occupied_port() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(!is_port_available(port));
        drop(listener);
        assert!(is_port_available(port));
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_is_server_responsive_on_listening_port() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        assert!(is_server_responsive(port).await);
        drop(listener);
        assert!(!is_server_responsive(port).await);
    }

    #[test]
    #[cfg(desktop)]
    fn test_parse_http_status() {
        assert_eq!(parse_http_status(b"HTTP/1.1 200 OK\r\n\r\n"), Some(200));
        assert_eq!(
            parse_http_status(b"HTTP/1.1 401 Unauthorized\r\n"),
            Some(401)
        );
        assert_eq!(parse_http_status(b"HTTP/1.0 403 Forbidden\r\n"), Some(403));
        assert_eq!(parse_http_status(b"not http at all"), None);
        assert_eq!(parse_http_status(b""), None);
    }

    /// Spawn a one-shot TCP server that returns `response` to the first
    /// connection, and return the port it's listening on.
    #[cfg(desktop)]
    async fn spawn_canned_http_server(response: &'static str) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            if let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        port
    }

    /// Like `spawn_canned_http_server`, but answers every connection.
    #[cfg(desktop)]
    async fn spawn_repeating_http_server(response: &'static str) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });
        port
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_probe_server_usable_on_gptme_server() {
        let port = spawn_repeating_http_server(
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"message\":\"gptme v2 API\"}",
        )
        .await;
        assert_eq!(probe_server(port).await, ServerProbe::Usable);
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_probe_server_rejects_other_web_servers() {
        // `python3 -m http.server` answers 404; a single-page app answers 200
        // for any path.
        for response in [
            "HTTP/1.0 404 File not found\r\nConnection: close\r\n\r\n",
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n<!doctype html>",
        ] {
            let port = spawn_repeating_http_server(response).await;
            assert_eq!(probe_server(port).await, ServerProbe::Unreachable);
            assert_ne!(resolve_server_port(port, false).await, port);
        }
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_probe_server_auth_required_on_401() {
        let port =
            spawn_canned_http_server("HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                .await;
        assert_eq!(probe_server(port).await, ServerProbe::AuthRequired);
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_probe_server_unreachable_when_nothing_listening() {
        // Bind then drop to obtain a port nothing is listening on.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        assert_eq!(probe_server(port).await, ServerProbe::Unreachable);
    }

    #[test]
    fn test_extract_auth_code_valid() {
        let url = url::Url::parse("gptme://pairing-complete?code=abc123def").unwrap();
        assert_eq!(extract_auth_code(&url), Some("abc123def".to_string()));
    }

    #[test]
    fn test_extract_auth_code_hex() {
        let url = url::Url::parse("gptme://callback?code=deadBEEF42").unwrap();
        assert_eq!(extract_auth_code(&url), Some("deadBEEF42".to_string()));
    }

    #[test]
    fn test_extract_auth_code_preserves_base64url_chars() {
        // OAuth codes use base64url encoding: A-Za-z0-9 plus hyphen and underscore.
        // The old alphanumeric-only filter silently stripped these, causing exchange failures.
        let url = url::Url::parse("gptme://callback?code=abc-def_ghi%3Djkl").unwrap();
        let code = extract_auth_code(&url).unwrap();
        assert_eq!(code, "abc-def_ghi=jkl");
    }

    #[test]
    fn test_extract_auth_code_preserves_plus_and_slash() {
        let url = url::Url::parse("gptme://callback?code=abc%2Bdef%2Fghi").unwrap();
        assert_eq!(extract_auth_code(&url).unwrap(), "abc+def/ghi");
    }

    #[test]
    fn test_extract_auth_code_empty_code_returns_none() {
        let url = url::Url::parse("gptme://callback?code=").unwrap();
        assert_eq!(extract_auth_code(&url), None);
    }

    fn json_literal_from_injection_js(js: &str) -> &str {
        const PREFIX: &str = "window.location.hash = '#code=' + encodeURIComponent(";
        const SUFFIX: &str = "); window.location.reload();";
        assert!(
            js.starts_with(PREFIX),
            "unexpected injection JS prefix: {js}"
        );
        assert!(js.ends_with(SUFFIX), "unexpected injection JS suffix: {js}");
        &js[PREFIX.len()..js.len() - SUFFIX.len()]
    }

    #[test]
    fn test_auth_code_injection_js_roundtrips_json_for_oauth_and_hostile_chars() {
        let cases = [
            "abc-def_ghi=jkl",
            "a+b/c==",
            "foo\"bar\\baz",
            "<script>alert(1)</script>",
            "percent%2Fencoded",
            "code with space",
            "line\nfeed",
        ];
        for code in cases {
            let js = auth_code_injection_js(code);
            let json_literal = json_literal_from_injection_js(&js);
            let recovered: String =
                serde_json::from_str(json_literal).expect("injection JS is not a JSON string");
            assert_eq!(recovered, code, "round-trip failed for {code:?}");
        }
    }

    #[test]
    fn test_auth_code_injection_js_escapes_quotes_and_backslashes() {
        let js = auth_code_injection_js("foo\"bar\\baz");
        let json_literal = json_literal_from_injection_js(&js);
        assert_eq!(json_literal, r#""foo\"bar\\baz""#);
        assert!(
            !js.contains(r#"encodeURIComponent("foo"bar"#),
            "unescaped quote would terminate the JS string: {js}"
        );
    }

    #[test]
    fn test_extract_auth_code_missing() {
        let url = url::Url::parse("gptme://pairing-complete?other=value").unwrap();
        assert_eq!(extract_auth_code(&url), None);
    }

    #[test]
    fn test_extract_auth_code_no_query() {
        let url = url::Url::parse("gptme://pairing-complete").unwrap();
        assert_eq!(extract_auth_code(&url), None);
    }

    #[test]
    fn test_server_status_serialization() {
        let status = ServerStatus {
            running: false,
            port: 5700,
            port_available: true,
            manages_local_server: true,
            existing_server_detected: false,
            auth_token: Some("test-token".to_string()),
        };
        let json = serde_json::to_string(&status).unwrap();
        assert!(json.contains("\"running\":false"));
        assert!(json.contains("\"port\":5700"));
        assert!(json.contains("\"port_available\":true"));
        assert!(json.contains("\"manages_local_server\":true"));
        assert!(json.contains("\"existing_server_detected\":false"));
        assert!(json.contains("\"auth_token\":\"test-token\""));
    }

    #[test]
    #[cfg(desktop)]
    fn test_server_process_initial_state() {
        let handle: Arc<Mutex<Option<tauri_plugin_shell::process::CommandChild>>> =
            Arc::new(Mutex::new(None));
        let running = handle.lock().map(|guard| guard.is_some()).unwrap_or(false);
        assert!(!running);
    }

    #[test]
    #[cfg(desktop)]
    fn test_server_process_state_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ServerProcess>();
    }

    #[test]
    #[cfg(desktop)]
    fn test_get_server_status_reports_running_via_ipc() {
        let app = build_test_app();
        let webview = build_test_webview(&app);
        let _server = seed_running_server(&app);

        let status = invoke_server_status(&webview);
        assert!(status.running);
        assert_eq!(status.port, GPTME_SERVER_PORT);
        assert!(status.manages_local_server);
        assert!(!status.existing_server_detected);

        assert_ipc_response(&webview, test_invoke_request("stop_server"), Ok(()));
    }

    #[test]
    #[cfg(desktop)]
    fn test_start_server_rejects_duplicate_running_process_via_ipc() {
        let app = build_test_app();
        let webview = build_test_webview(&app);
        let _server = seed_running_server(&app);

        assert_ipc_response(
            &webview,
            test_invoke_request("start_server"),
            Err("Server is already running".to_string()),
        );

        assert_ipc_response(&webview, test_invoke_request("stop_server"), Ok(()));
    }

    #[test]
    #[cfg(desktop)]
    fn test_stop_server_clears_running_state_via_ipc() {
        let app = build_test_app();
        let webview = build_test_webview(&app);
        let _server = seed_running_server(&app);

        assert!(invoke_server_status(&webview).running);
        assert_ipc_response(&webview, test_invoke_request("stop_server"), Ok(()));
        assert!(!invoke_server_status(&webview).running);

        let state = app.state::<ServerProcess>();
        assert!(state.child.lock().unwrap().is_none());
        assert!(!state.owns_port.load(Ordering::Relaxed));
    }

    /// Spawn `sh -c script` with `$1` set to a fresh path prefix in the temp
    /// dir, and wait until the script has created `$1.ready`.
    #[cfg(all(desktop, unix))]
    fn spawn_shell_child(
        app: &tauri::App<MockRuntime>,
        script: &str,
    ) -> (
        TestCommandReceiver,
        tauri_plugin_shell::process::CommandChild,
        std::path::PathBuf,
    ) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base =
            std::env::temp_dir().join(format!("gptme-tauri-stop-{}-{}", std::process::id(), nanos));
        let (events, child) = app
            .shell()
            .command("sh")
            .args(["-c", script, "sh", base.to_str().unwrap()])
            .spawn()
            .unwrap();
        let ready = base.with_extension("ready");
        assert!(
            wait_until(std::time::Duration::from_secs(5), || ready.exists()),
            "child script never became ready"
        );
        (events, child, base)
    }

    #[cfg(all(desktop, unix))]
    fn wait_until(timeout: std::time::Duration, mut done: impl FnMut() -> bool) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            if done() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        done()
    }

    #[cfg(all(desktop, unix))]
    fn pid_exists(pid: u32) -> bool {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap()
    }

    #[test]
    #[cfg(all(desktop, unix))]
    fn test_stop_sidecar_lets_the_server_clean_up_on_sigterm() {
        // Stands in for the PyInstaller bootloader, which removes its
        // /tmp/_MEI* folder only when it gets to exit normally (#7196).
        let app = build_test_app();
        let (_events, child, base) = spawn_shell_child(
            &app,
            r#"trap 'touch "$1.cleaned"; exit 0' TERM; touch "$1.ready"; while :; do sleep 0.05; done"#,
        );
        let pid = child.pid();
        let started = std::time::Instant::now();

        assert_eq!(
            stop_sidecar(child, std::time::Duration::from_secs(5)),
            Ok(())
        );

        assert!(
            base.with_extension("cleaned").exists(),
            "server was not given the chance to clean up"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert!(!pid_exists(pid));
        let _ = std::fs::remove_file(base.with_extension("ready"));
        let _ = std::fs::remove_file(base.with_extension("cleaned"));
    }

    #[test]
    #[cfg(all(desktop, unix))]
    fn test_stop_sidecar_kills_a_server_that_ignores_sigterm() {
        let app = build_test_app();
        let (_events, child, base) = spawn_shell_child(
            &app,
            r#"trap '' TERM; touch "$1.ready"; while :; do sleep 0.05; done"#,
        );
        let pid = child.pid();

        assert_eq!(
            stop_sidecar(child, std::time::Duration::from_millis(300)),
            Ok(())
        );

        assert!(
            wait_until(std::time::Duration::from_secs(5), || !pid_exists(pid)),
            "server that ignores SIGTERM was not killed"
        );
        let _ = std::fs::remove_file(base.with_extension("ready"));
    }

    #[test]
    fn test_desktop_cors_origin_allows_dev_and_embedded_frontends() {
        let origins: Vec<_> = desktop_cors_origin().split(',').collect();
        assert!(origins.contains(&"http://localhost:5701"));
        assert!(origins.contains(&"tauri://localhost"));
        assert!(origins.contains(&"http://tauri.localhost"));
        assert!(origins.contains(&"https://tauri.localhost"));
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_resolve_server_port_keeps_a_free_port() {
        let port = free_local_port().unwrap();
        assert_eq!(resolve_server_port(port, false).await, port);
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_resolve_server_port_moves_off_a_port_held_by_another_program() {
        // A listener that accepts and never answers: not a usable gptme-server.
        let holder = TcpListener::bind("127.0.0.1:0").unwrap();
        let taken = holder.local_addr().unwrap().port();
        let chosen = resolve_server_port(taken, false).await;
        assert_ne!(chosen, taken);
        assert!(is_port_available(chosen));
    }

    #[tokio::test]
    #[cfg(desktop)]
    async fn test_resolve_server_port_keeps_an_explicit_port_even_when_taken() {
        let holder = TcpListener::bind("127.0.0.1:0").unwrap();
        let taken = holder.local_addr().unwrap().port();
        assert_eq!(resolve_server_port(taken, true).await, taken);
    }

    #[test]
    fn test_gptme_server_port_constant() {
        assert_eq!(GPTME_SERVER_PORT, 5700);
    }
}
