import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote as urlquote

# Re-entrance guard: SIGTERM can fire while a previous invocation is still
# running (e.g. during a buffered write).  A module-level flag lets the
# second invocation exit immediately rather than crashing with
# "RuntimeError: reentrant call inside <_io.BufferedWriter name='<stderr>'>".
_sigterm_received = False


def _write_stderr_best_effort(message: bytes) -> None:
    """Write straight to fd 2, ignoring a closed or broken stderr.

    When the parent that read our stderr is gone, ``os.write`` raises
    ``BrokenPipeError``.  Raised from a signal handler it would replace the
    ``KeyboardInterrupt`` that starts the graceful shutdown, and a broad
    ``except OSError`` in the main thread could swallow it.
    """
    try:
        os.write(2, message)
    except OSError:
        pass


# Install a minimal SIGTERM handler at module level — before the slow
# gptme/Flask imports that follow — so SIGTERM during startup produces
# diagnostic output rather than silently terminating the process
# (gptme/gptme#3589).  This handler is scoped to the CLI module: it only
# activates when gptme.server.cli is imported (i.e. the server entrypoint
# is being used), never when a caller only imports gptme.server.app.
# _install_sigterm_handler() upgrades it to a logger-aware version once
# init_logging() has run inside serve().
def _startup_sigterm_handler(signum: int, frame: object) -> None:
    global _sigterm_received
    if _sigterm_received:
        return
    _sigterm_received = True
    # os.write() goes directly to the fd without Python's BufferedWriter, so
    # it is safe to call from a signal handler (POSIX async-signal-safe).
    _write_stderr_best_effort(
        b"Received SIGTERM during startup, shutting down gracefully\n"
    )
    raise KeyboardInterrupt


# Guard against non-main-thread imports (signal.signal raises ValueError
# from a worker thread) and against overriding a *callable* handler the host
# process may have installed (e.g. an embedder that sets its own graceful
# shutdown handler before importing gptme.server.cli).  We install over
# SIG_DFL (the OS default) and SIG_IGN — the latter may be inherited from a
# parent process (e.g. a test runner or daemon supervisor) and does not
# indicate a deliberate embedder choice.  Only an explicit callable handler
# from the current process is left intact (gptme/gptme#3597).
if threading.current_thread() is threading.main_thread() and not callable(
    signal.getsignal(signal.SIGTERM)
):
    signal.signal(signal.SIGTERM, _startup_sigterm_handler)

import click
from click_default_group import DefaultGroup

from gptme.config import get_config, resolve_model_source, set_config_from_workspace

from ..cli.completion import complete_model
from ..cli.fatal_error import ReportLogsDirError
from ..dirs import get_logs_dir
from ..init import init, init_logging
from ..telemetry import init_telemetry, shutdown_telemetry
from ..util.ca_bundle import use_certifi_without_system_store
from ..util.env_file import load_user_dotenv
from ..util.install import get_extras_install_command
from .constants import _pick_fallback_model
from .token_file import read_token_file, remove_token_file, write_token_file

# NOTE: `.app` and `.auth` import flask at module scope, so they are imported
# inside the commands that need them rather than here.  Importing them at
# module scope makes the `server` extras check in main() below unreachable:
# `gptme-server` dies with `ModuleNotFoundError: No module named 'flask'`
# during the console-script import, before any gptme code runs (gptme/gptme#290).

logger = logging.getLogger(__name__)


def _default_tool_names() -> list[str]:
    """The tools ``+a`` adds to and ``-a`` removes from.

    Plugins can bring default tools, so they are discovered first, after the
    trust decision that gates them. Both steps are repeated by init(). MCP tools
    are left out: a new conversation gets them only when they are named.
    """
    from ..config.trust import approve_project_config
    from ..init import _init_plugins
    from ..tools import get_toolchain

    approve_project_config(False, server=True)
    _init_plugins()
    return [t.name for t in get_toolchain(None, strict=False, include_mcp=False)]


def _parse_tools_allowlist(tools: str | None) -> list[str] | None:
    """Parse the --tools value into an allowlist for init() and create_app().

    Takes the same syntax as the main `gptme` CLI:
    - ``None`` (flag not passed) -> ``None`` ("use default tools", no limit).
    - ``"none"`` -> ``[]`` (disable all tools).
    - ``"+a,b"``/``"-a,-b"`` -> the default tools with or without these; a lone
      sign, e.g. from an empty variable, -> the default tools as the limit.
    - otherwise -> the comma-separated list of tool names.

    An exclusion that names no tool is an error: the tool it was meant for would
    stay allowed.
    """
    from ..tools import get_available_tools, resolve_tool_allowlist_spec
    from ..tools._allowlist import expand_tool_allowlist_presets, parse_tool_specs

    if tools is None:
        return None
    if not tools.replace(",", "").strip():
        return []  # only separators: selects nothing
    try:
        spec = parse_tool_specs([tools])
        if spec is None:  # a lone sign
            return _default_tool_names()
        if not spec.startswith(("+", "-")):
            names = [t for t in spec.split(",") if t]
        else:
            defaults = _default_tool_names()
            if spec.startswith("-"):
                known = {t.name for t in get_available_tools()}
                if unknown := [t for t in spec[1:].split(",") if t not in known]:
                    raise ValueError(
                        f"cannot exclude {', '.join(unknown)}: no such tool "
                        "(patterns and tool files cannot be excluded)"
                    )
            names, _ = resolve_tool_allowlist_spec(
                spec, default_tools=defaults, interactive=False, include_mcp=False
            )
        expand_tool_allowlist_presets(names)  # rejects a preset mixed with tools
    except ValueError as e:
        raise click.UsageError(f"Invalid --tools {tools!r}: {e}") from e
    return names


def _bind_without_name_lookup() -> None:
    """Let the server listen without asking for the name of its address first.

    ``http.server.HTTPServer`` looks that name up when it binds
    (``socket.getfqdn``). Nothing uses it, and on macOS the answer can take
    35 seconds, in which nobody can connect.
    """
    import socketserver

    from werkzeug.serving import BaseWSGIServer

    def server_bind(server: BaseWSGIServer) -> None:
        socketserver.TCPServer.server_bind(server)
        if isinstance(server.server_address, tuple):  # not for --host unix://PATH
            server.server_name = str(server.server_address[0])
            server.server_port = server.server_address[1]

    BaseWSGIServer.server_bind = server_bind  # type: ignore[method-assign,assignment]


def _is_reloader_parent(debug: bool) -> bool:
    """Whether this is Werkzeug's reloader parent, which never serves requests.

    Under ``--debug`` the reloader re-runs the CLI in a child process that
    serves; the parent only watches files.
    """
    return debug and os.environ.get("WERKZEUG_RUN_MAIN") != "true"


def _pid_alive(pid: int) -> bool:
    """Check if a PID is still alive on this host.

    Uses kill(pid, 0) which sends no signal but checks for the existence and
    permission to signal the target. Returns False if the process is gone or
    if EPERM means the PID was recycled by a different user.
    """
    if sys.platform == "win32":
        return _pid_alive_windows(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # PID exists but we can't signal it — likely recycled to a different
        # user. Treat as dead so we don't keep watching a stale PID.
        return False


def _pid_alive_windows(pid: int) -> bool:
    # os.kill(pid, 0) is no existence check here: signal 0 is CTRL_C_EVENT, so
    # it fails with WinError 87 or sends Ctrl+C to a console process group.
    import ctypes

    synchronize = 0x00100000
    wait_timeout = 0x00000102
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(synchronize, False, pid)
    if not handle:
        return False
    try:
        # A process handle is signalled once the process has exited.
        return bool(kernel32.WaitForSingleObject(handle, 0) == wait_timeout)
    finally:
        kernel32.CloseHandle(handle)


def _start_parent_death_watcher(
    watch_pid: int | None = None, poll_interval: float = 0.5
) -> None:
    """Spawn a daemon thread that exits the process when a watched PID dies.

    Tauri's macOS Cmd+Q can terminate the parent before its cleanup handlers
    dispatch SIGKILL to sidecars (gptme/gptme#2260). When that happens, the
    kernel reparents the orphan to PID 1 (launchd). We detect parent death and
    self-terminate via SIGTERM so server shutdown still runs.

    If `watch_pid` is given, we watch that specific PID (e.g. the Tauri grand-
    parent PID, which is needed for PyInstaller-bundled servers because the
    PyInstaller bootloader survives parent death and stays our `getppid()`).
    Otherwise we watch our direct parent.
    """
    if watch_pid is None:
        watch_pid = os.getppid()
    if watch_pid <= 1:
        # PID 0/1 means we're already orphaned or run directly under init —
        # there's nothing meaningful to watch.
        return

    initial_pid = watch_pid

    def _watcher() -> None:
        while True:
            time.sleep(poll_interval)
            if not _pid_alive(initial_pid):
                try:
                    logger.warning(
                        "Watched PID %d is gone, shutting down gptme-server",
                        initial_pid,
                    )
                except BaseException:
                    # When the dead parent was reading our stdout (the Tauri
                    # sidecar pipe), Rich turns BrokenPipeError into
                    # SystemExit, which would end this thread before the kill.
                    pass
                # Send SIGTERM to ourselves so Flask's signal handlers run and
                # the `finally: shutdown_telemetry()` block fires.
                if sys.platform == "win32":
                    # os.kill(pid, SIGTERM) is TerminateProcess on Windows: the
                    # handler never runs and the `finally:` cleanup is skipped.
                    signal.raise_signal(signal.SIGTERM)
                else:
                    os.kill(os.getpid(), signal.SIGTERM)
                return

    thread = threading.Thread(target=_watcher, name="parent-death-watcher", daemon=True)
    thread.start()


def _install_sigterm_handler() -> None:
    """Upgrade the startup SIGTERM handler to use the logger.

    Called from ``serve()`` right after ``init_logging()`` so the handler can
    emit a structured log line rather than writing directly to stderr.  The
    module-level ``_startup_sigterm_handler`` already handles any SIGTERM that
    arrives during the import phase (before this upgrade runs).

    Both handlers re-raise SIGTERM as ``KeyboardInterrupt``, routing it through
    Werkzeug's clean-shutdown path so the ``finally: shutdown_telemetry()``
    block runs on ``systemctl stop``, container scale-down, or rolling restarts
    (gptme/gptme#3589).

    Signal handlers can only be installed from the main thread; this is called
    from the ``serve`` command, which runs there.

    Only upgrades our own startup handler, the OS default (SIG_DFL), or an
    inherited SIG_IGN.  A *callable* handler installed by an embedder before
    calling ``serve()`` is left intact (gptme/gptme#3597).  SIG_IGN is treated
    like SIG_DFL because it can be inherited from a parent process (daemon
    supervisor, test runner) and does not indicate a deliberate embedder choice
    — refusing to upgrade it would silently disable graceful shutdown for servers
    started under such supervisors.
    """
    current = signal.getsignal(signal.SIGTERM)
    if callable(current) and current is not _startup_sigterm_handler:
        # An embedder installed a custom callable handler; don't override it.
        return

    def _handle_sigterm(signum, frame):
        global _sigterm_received
        if _sigterm_received:
            return
        _sigterm_received = True
        # os.write() is POSIX async-signal-safe: it bypasses Python's
        # BufferedWriter, which raises RuntimeError on reentrant calls
        # (gptme/gptme#3589).  logger.info() is NOT safe in signal handlers
        # (acquires locks, uses buffered I/O) so we omit it here.
        _write_stderr_best_effort(b"Received SIGTERM, shutting down gracefully\n")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)


@click.group(cls=DefaultGroup, default="serve", default_if_no_args=True)
def main():
    """gptme server commands."""
    # if flask not installed, ask the user to install `server` extras
    try:
        __import__("flask")
    except ImportError:
        logger.error(
            "gptme installed without needed extras for server. Install them with: "
            + get_extras_install_command("server")
        )
        exit(1)


@main.command("serve", cls=ReportLogsDirError)
@click.option("--debug", is_flag=True, help="Debug mode")
@click.option("-v", "--verbose", is_flag=True, help="Verbose output")
@click.option(
    "--model",
    default=None,
    help="Model to use by default, can be overridden in each request.",
    shell_complete=complete_model,
)
@click.option(
    "--host",
    default="127.0.0.1",
    envvar="GPTME_SERVER_HOST",
    help="Host to bind the server to.",
)
@click.option(
    "--port",
    default=5700,
    type=click.IntRange(0, 65535),
    envvar="GPTME_SERVER_PORT",
    help="Port to run the server on.",
)
@click.option(
    "--tools",
    multiple=True,
    help="Tools to enable (comma separated). '+name' adds to the default tools, "
    "'-name' removes from them, 'none' disables all. A name can be the path of "
    "your own tool file. Conversations cannot use any other tools.",
)
@click.option(
    "--cors-origin",
    default=None,
    help=(
        "CORS origin(s) to allow. Use '*' to allow all origins. Pass a "
        "comma-separated list to allow multiple origins, e.g. "
        "``https://chat.gptme.org,tauri://localhost,http://tauri.localhost``. "
        "Set this to the origin of the web UI you load (for the hosted UI, "
        "``https://chat.gptme.org``)."
    ),
)
@click.option(
    "--allowed-hosts",
    default=None,
    envvar="GPTME_SERVER_ALLOWED_HOSTS",
    help=(
        "Comma-separated hostnames to accept in the Host header, in addition "
        "to the built-in localhost/127.0.0.1/[::1] allow-list. Relevant when "
        "bearer auth is explicitly disabled with GPTME_DISABLE_AUTH. Can also "
        "be set via the GPTME_SERVER_ALLOWED_HOSTS environment variable."
    ),
)
@click.option(
    "--webui-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    envvar="GPTME_WEBUI_DIR",
    help=(
        "Directory containing a web UI build to serve instead of the bundled "
        "modern UI. Can also be set via the GPTME_WEBUI_DIR environment variable."
    ),
)
@click.option(
    "--exit-on-parent-death",
    is_flag=True,
    default=False,
    help=(
        "Exit when the parent process dies. Useful when run as a sidecar "
        "(e.g. by gptme-tauri) to avoid orphaned servers when the parent "
        "exits without cleaning up children (gptme/gptme#2260)."
    ),
)
@click.option(
    "--watch-pid",
    type=int,
    default=None,
    help=(
        "PID to watch for liveness. If the PID disappears the server exits. "
        "Used by gptme-tauri to pass its own PID so PyInstaller-bundled servers "
        "can detect Tauri exit even when the bootloader survives reparenting."
    ),
)
@click.option(
    "--default-profile",
    default=None,
    envvar="GPTME_SERVER_DEFAULT_PROFILE",
    help=(
        "Default agent profile to apply to new conversations that don't specify "
        "a system prompt. Useful for specialized deployments such as the "
        "computer-use Docker container where every session should use the "
        "'computer-use' backend-selection policy. "
        "Must be a valid profile name (e.g. 'computer-use', 'browser-use'). "
        "Applies the profile's system prompt only; limit the tools with --tools. "
        "Can also be set via the GPTME_SERVER_DEFAULT_PROFILE environment variable."
    ),
)
@click.option(
    "--default-workspace",
    default=None,
    envvar="GPTME_SERVER_DEFAULT_WORKSPACE",
    type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help=(
        "Default workspace for new conversations that don't specify one, e.g. "
        "an agent's repository on a deployment that serves that agent. Without "
        "it, new conversations get an isolated per-conversation workspace "
        "(@log). An explicit client workspace, including '@log', still wins. "
        "Can also be set via the GPTME_SERVER_DEFAULT_WORKSPACE environment variable."
    ),
)
@click.option(
    "--voice",
    is_flag=True,
    default=False,
    help=(
        "Enable realtime voice: start a gptme-voice sidecar for each realtime "
        "provider with an API key (OPENAI_API_KEY, XAI_API_KEY). Requires "
        "gptme-voice. Can also be set via GPTME_SERVER_VOICE=1."
    ),
)
def serve(
    debug: bool,
    verbose: bool,
    model: str | None,
    host: str,
    port: int,
    tools: tuple[str, ...],
    cors_origin: str | None,
    allowed_hosts: str | None,
    webui_dir: Path | None,
    exit_on_parent_death: bool,
    watch_pid: int | None,
    default_profile: str | None,
    default_workspace: str | None,
    voice: bool,
):  # pragma: no cover
    """Starts a server and web UI for gptme."""
    from .app import create_app
    from .auth import init_auth

    init_logging(verbose, compact=False)
    # Upgrade the module-level startup SIGTERM handler (stderr-only) to the
    # logger-aware version now that init_logging() has run.
    _install_sigterm_handler()
    set_config_from_workspace(Path.cwd())

    if exit_on_parent_death or watch_pid is not None:
        _start_parent_death_watcher(watch_pid=watch_pid)

    # Load .env before resolving the configured model. init() loads it too, but
    # that happens after this resolution, so a MODEL set only in .env would be
    # missed here and the operator's provider choice silently dropped
    # (gptme/gptme#5354). Loading twice is harmless: dotenv does not override
    # variables that are already set.
    load_user_dotenv()

    # Without a logs directory no conversation can be saved: refuse to start
    # rather than fail every request. After .env, which may set its location.
    get_logs_dir()

    # After .env (a private CA set there must win) and logging (so the choice is
    # logged), before init() builds any provider client: httpx2 reads
    # SSL_CERT_FILE when it builds a TLS context (gptme/gptme#7198).
    use_certifi_without_system_store()

    # A model pinned by the operator (--model, MODEL/GPTME_MODEL in the
    # environment, .env or config, [models].default) is a deliberate provider
    # choice: never silently substitute a different provider when it cannot
    # be initialized (gptme/gptme#5353). Only auto-detect a fallback when no
    # model was configured at all.
    configured_model: str | None = None
    resolution = resolve_model_source(get_config(), cli_model=model)
    if resolution is not None:
        configured_model = resolution[0]

    # Once, for init() and as the limit that create_app() sets on conversations.
    tool_allowlist = _parse_tools_allowlist(",".join(tools) if tools else None)

    def init_server(model: str | None, require_llm: bool = True) -> None:
        from ..tools import UnknownToolError  # fmt: skip

        try:
            init(
                model,
                interactive=False,
                tool_allowlist=tool_allowlist,
                tool_format="markdown",
                server=True,
                require_llm=require_llm,
            )
        except UnknownToolError as e:
            # --tools or TOOL_ALLOWLIST names a tool that isn't there, or the
            # setting cannot be parsed.
            raise click.ClickException(str(e)) from e

    # Try to initialize with provided/configured model
    # If init fails due to missing model/API keys, use fallback
    try:
        init_server(model)
    except (ValueError, KeyError) as e:
        error_msg = str(e)
        is_config_error = (
            "No API key found" in error_msg
            or "No provider configured" in error_msg
            or "No model specified" in error_msg
            or "requires specifying a model" in error_msg
            or "not set in env or config" in error_msg
            or "not set in env/config or credentials.toml" in error_msg
        )

        if not is_config_error:
            raise

        if configured_model:
            # Never switch providers on an explicit model: that would send
            # conversations to a provider the operator did not choose.
            # Start in the same degraded/setup mode as with no keys at all.
            logger.error(
                "Cannot initialize the configured model %s: %s. "
                "Not falling back to another provider. Starting in setup mode — "
                "configure this provider's API key (or pass a different --model) "
                "and restart.",
                configured_model,
                error_msg.split("\n", 1)[0],
            )
            init_server(configured_model, require_llm=False)
        else:
            # No model configured (first-run desktop/Tauri): pick a fallback
            # that matches an available provider so we don't try (and fail) to
            # use Anthropic when the user only has e.g. OpenAI keys.
            fallback_model = _pick_fallback_model()
            logger.warning(
                f"No default model configured. Using fallback: {fallback_model}. "
                "Set MODEL environment variable or use --model flag for explicit configuration."
            )
            # require_llm=False: if the fallback provider also has no API key
            # (e.g. first-run Tauri with no keys configured), start the server
            # in degraded mode so the user can configure a provider via the UI.
            init_server(fallback_model, require_llm=False)

    # Initialize telemetry (server is API/WebUI driven, not CLI interactive)
    init_telemetry(
        service_name="gptme-server",
        enable_flask_instrumentation=True,
        interactive=None,
    )

    click.echo("Initialization complete, starting server")

    # Initialize authentication and display token
    token = init_auth(host=host, display=True)
    # Share an auto-generated token with local clients (`/restart web`,
    # `gptme-server token`); a token from the environment is already known.
    shared_token = token if token and not os.environ.get("GPTME_SERVER_TOKEN") else None
    if token:
        # Fragment (not query) so the token is not sent to the server or logged
        # as a request URL. The bundled UI reads #userToken= and then strips it.
        # Echo (not logger) so the URL is copyable on one line.
        display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        # IPv6 literals need square brackets in URLs (e.g. ::1 → [::1])
        if ":" in display_host:
            display_host = f"[{display_host}]"
        url = f"http://{display_host}:{port}/"
        # A token from the environment goes only to a terminal: piped output
        # ends up in log files (desktop app, service journal, container logs).
        if shared_token or sys.stdout.isatty():
            url += f"#userToken={urlquote(token, safe='')}"
        click.echo(f"Open the UI: {url}")

    app = create_app(
        cors_origin=cors_origin,
        host=host,
        webui_dir=webui_dir,
        default_profile=default_profile,
        default_workspace=default_workspace,
        tool_allowlist=tool_allowlist,
        allowed_hosts=[h.strip() for h in allowed_hosts.split(",") if h.strip()]
        if allowed_hosts
        else None,
    )

    from .voice_api import init_voice, voice_enabled_from_env

    # Only the serving process starts sidecars (not the reloader's parent).
    if (voice or voice_enabled_from_env()) and not _is_reloader_parent(debug):
        from ..llm.models import get_default_model  # fmt: skip

        default_model = get_default_model()
        init_voice(
            host=host,
            port=port,
            token=token,
            workspace=Path.cwd(),
            model=default_model.full if default_model else None,
        )

    try:
        # Written inside the try so a failed startup still removes it.
        if shared_token:
            write_token_file(shared_token)
        # A slash command that asks a question (`/rename`) would wait for an answer
        # in this terminal and keep its conversation busy until then. With nothing
        # to read, the question fails at once. --debug keeps it for breakpoint().
        if not debug:
            sys.stdin = open(os.devnull, encoding="utf-8")
        _bind_without_name_lookup()
        # Flask would otherwise load .env/.flaskenv from the working directory.
        app.run(debug=debug, host=host, port=port, load_dotenv=False)
    finally:
        if shared_token:
            remove_token_file(shared_token)
        shutdown_telemetry()


@main.command("token")
def show_token():
    """Display the server authentication token."""
    from .auth import get_server_token

    # A running server with an auto-generated token shares it via the token
    # file; generating a fresh one here would print a token nobody accepts.
    token = (
        None if os.environ.get("GPTME_SERVER_TOKEN") else read_token_file()
    ) or get_server_token()
    if token:
        click.echo("=" * 60)
        click.echo("gptme-server Authentication Token")
        click.echo("=" * 60)
        click.echo(f"Token: {token}")
        click.echo("")
        click.echo("Use this token in the Authorization header:")
        click.echo(f"  Authorization: Bearer {token}")
        click.echo("=" * 60)
    else:
        click.echo("=" * 60)
        click.echo("gptme-server Authentication")
        click.echo("=" * 60)
        click.echo("Authentication is DISABLED (no token configured)")
        click.echo("")
        click.echo(
            "To enable authentication, set the GPTME_SERVER_TOKEN environment variable:"
        )
        click.echo("  GPTME_SERVER_TOKEN=your-secret-token gptme-server serve")
        click.echo("=" * 60)


@main.command("pair")
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Address the device reaches the server on (the machine's LAN address for another device)",
)
@click.option("--port", default=5700, show_default=True, help="Port of the server")
def pair_device(host: str, port: int) -> None:
    """Show a code that pairs one more device (valid five minutes, used once).

    The device keeps working after the server restarts, until you remove it
    with ``gptme-server devices remove``. Not written to any log.
    """
    from . import devices

    try:
        code, ttl = devices.create_pairing_code()
    except OSError as e:
        raise click.ClickException(str(e)) from e
    if ":" in host:
        host = f"[{host}]"
    shown = devices.format_code(code)
    click.echo(f"Pairing code: {shown}")
    # A wildcard bind address is not an address anyone can open. A loopback one
    # works for a browser on this machine, which is where a refused key shows up.
    if host.strip("[]") not in ("0.0.0.0", "::"):
        click.echo(f"Or open:      http://{host}:{port}/#pair={shown}")
    click.echo(f"Valid for {ttl // 60} minutes and for one device.")


@main.group("devices", invoke_without_command=True)
@click.pass_context
def devices_group(ctx: click.Context) -> None:
    """List the devices paired with this server, or remove one."""
    if ctx.invoked_subcommand is not None:
        return
    import datetime

    from . import devices

    listed = devices.list_devices()
    if not listed:
        click.echo("No devices paired. Make a code with: gptme-server pair")
        return
    for d in listed:
        seen = (
            datetime.datetime.fromtimestamp(d["last_seen"])
            .astimezone()
            .strftime("%Y-%m-%d %H:%M")
        )
        click.echo(f"{d['id']}  {d['name']}  (last here {seen})")


@devices_group.command("remove")
@click.argument("device_id")
def remove_device(device_id: str) -> None:
    """End a device: its next request is refused."""
    from . import devices

    try:
        found = devices.remove_device(device_id)
    except OSError as e:
        raise click.ClickException(f"{e}. The device is still paired.") from e
    if not found:
        raise click.ClickException(f"No paired device {device_id}")
    click.echo(f"Removed {device_id}")


@main.command("a2a-repair")
@click.argument("task_id")
@click.option(
    "--grant-id",
    default=None,
    help="Require this owning grant ID before releasing the reservation.",
)
def repair_a2a_reservation(task_id: str, grant_id: str | None):
    """Release a stuck A2A peer reservation after verifying the task stopped."""
    from .a2a_reservations import PeerTaskStore

    if not task_id.strip():
        raise click.ClickException("task_id must not be empty")
    store = PeerTaskStore(get_logs_dir())
    try:
        result = store.repair(task_id, grant_id=grant_id)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if result is None:
        raise click.ClickException(f"No A2A reservation found for task {task_id}")
    owner, was_active = result
    if was_active:
        click.echo(f"Released A2A reservation for task {task_id} (grant {owner})")
    else:
        click.echo(
            f"A2A reservation for task {task_id} (grant {owner}) is already inactive"
        )


@main.command("openapi")
@click.option(
    "-o",
    "--output",
    default="openapi.json",
    show_default=True,
    help="Output file path, or - to print the specification.",
)
def generate_openapi(output: str):
    """Generate OpenAPI specification without starting server."""
    from .app import create_app

    app = create_app()
    with app.app_context():
        from .openapi_docs import generate_openapi_spec

        spec = generate_openapi_spec()

        if output == "-":
            click.echo(json.dumps(spec, indent=2))
            return

        with open(output, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)

        click.echo(f"OpenAPI specification generated: {output}")


if __name__ == "__main__":
    main()
