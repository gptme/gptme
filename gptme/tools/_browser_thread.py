import contextvars
import logging
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any, Literal, TypeVar, cast

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    sync_playwright,
)

from gptme.config import get_config

from ..util.install import get_browser_deps_command, get_browser_install_command
from ..util.output_scope import detach_output

logger = logging.getLogger(__name__)

T = TypeVar("T")

TIMEOUT = 20  # seconds - accounts for retry attempts with browser restarts

# Supported browser engines for the Playwright backend.
# Set GPTME_BROWSER_ENGINE=firefox to use Firefox instead of Chromium.
# Set GPTME_BROWSER_ENGINE to a filesystem path or executable name to use a
# custom browser binary (e.g. a fingerprint-patched Firefox build).
# Set GPTME_BROWSER_EXECUTABLE_PATH to specify a custom executable path
# independently of engine selection (e.g. for Chromium with a custom binary).
# Explicit constructor paths override this setting and legacy engine paths.
BrowserEngine = Literal["chromium", "firefox"]
_VALID_ENGINES: tuple[BrowserEngine, ...] = ("chromium", "firefox")

# Default context options applied to every browser context (and, in CDP mode,
# to the shared session context). Per-call request headers are layered on top
# at page creation time (see _create_page).
DEFAULT_CONTEXT_OPTIONS: dict[str, Any] = {
    "locale": "en-US",
    "geolocation": {"latitude": 37.773972, "longitude": 13.39},
    "permissions": ["geolocation"],
}

# Overrides set by load_browser_state() take priority over the environment.
# Keep the CLI/test owner (None) separate from named server conversations so
# switching callers or clearing one override never discards another's state.
_override_storage_state: Path | None = None
_conversation_storage_states: dict[str, Path] = {}


def set_storage_state_override(path: Path | None) -> None:
    """Set (or clear) the in-session storage-state override.

    Called by ``load_browser_state()`` so the next ``open_page()`` picks up the
    new authentication state without needing a process restart.
    """
    from gptme.hooks import current_conversation_id

    global _override_storage_state
    owner = current_conversation_id.get()
    if owner is None:
        _override_storage_state = path
    elif path is None:
        _conversation_storage_states.pop(owner, None)
    else:
        _conversation_storage_states[owner] = path


def get_context_options() -> dict[str, Any]:
    """Return browser context options, optionally loading a saved session state.

    Priority order for storage state:
    1. In-session override set by ``load_browser_state()`` (highest priority).
    2. ``GPTME_BROWSER_STORAGE_STATE`` environment variable.
    3. No storage state — fresh (unauthenticated) context (default).

    Typical workflow for one-time login + persistent sessions::

        # 1. Open the page and log in:
        open_page("https://x.com/login")
        fill_element("#username", "you@example.com")
        fill_element("#password", "hunter2")
        click_element("text=Log in")
        save_browser_state("~/.config/gptme/twitter-session.json")

        # 2a. Next time via env var (persists across restarts):
        export GPTME_BROWSER_STORAGE_STATE=~/.config/gptme/twitter-session.json
        gptme --agent-profile computer-use "tweet 'hello from gptme'"

        # 2b. Or load programmatically in the same session:
        load_browser_state("~/.config/gptme/twitter-session.json")
        open_page("https://x.com")  # opens with saved cookies
    """
    options = dict(DEFAULT_CONTEXT_OPTIONS)

    from gptme.hooks import current_conversation_id

    # Explicitly loaded credentials belong only to the loading conversation.
    # Operator-configured environment state remains the process-wide default.
    owner = current_conversation_id.get()
    override = (
        _override_storage_state
        if owner is None
        else _conversation_storage_states.get(owner)
    )
    if override is not None:
        options["storage_state"] = str(override)
        logger.info("Using in-session storage state override: %s", override)
        return options

    storage_path_raw = get_config().get_env("BROWSER_STORAGE_STATE")
    if storage_path_raw:
        storage_path = Path(storage_path_raw).expanduser()
        if storage_path.exists():
            options["storage_state"] = str(storage_path)
            logger.info("Loading browser storage state from %s", storage_path)
        else:
            logger.warning(
                "GPTME_BROWSER_STORAGE_STATE=%s does not exist — "
                "starting with a fresh (unauthenticated) session",
                storage_path_raw,
            )
    return options


def _is_connection_error(error: Exception) -> bool:
    """Check if error indicates browser connection failure"""
    error_msg = str(error).lower()
    return any(
        phrase in error_msg
        for phrase in [
            "connection closed",
            "browser has been closed",
            "target closed",
            "connection terminated",
            "pipe closed",
            "websocket error",
            "econnreset",
        ]
    )


@dataclass
class Command:
    func: Callable
    args: tuple
    kwargs: dict


Action = Literal["stop"]


def _parse_engine_env(raw: str) -> tuple[BrowserEngine, str | None]:
    """Parse a GPTME_BROWSER_ENGINE value into (engine, executable_path).

    Handles three forms:

    - **Named engine** — ``"chromium"`` or ``"firefox"`` → ``(engine, None)``
    - **Filesystem path** — value containing ``"/"`` or ``"\\"`` →
      ``("firefox", path)``
    - **PATH-resident executable** — resolved via :func:`shutil.which` →
      ``("firefox", resolved_path)``

    Custom executables default to the ``"firefox"`` engine because
    fingerprint-patched builds (e.g. Camoufox, invisible-playwright) are
    Firefox-based.  Returns ``("chromium", None)`` with a warning for
    unrecognised values.
    """
    lower = raw.lower()
    if lower in _VALID_ENGINES:
        return cast(BrowserEngine, lower), None

    # Filesystem path: contains a directory separator → treat as-is.
    if "/" in raw or "\\" in raw:
        logger.info(
            "GPTME_BROWSER_ENGINE='%s' looks like a path; "
            "using firefox engine with custom executable_path",
            raw,
        )
        return "firefox", raw

    # Executable name on PATH: resolve to absolute path.
    resolved = shutil.which(raw)
    if resolved:
        logger.info(
            "GPTME_BROWSER_ENGINE='%s' resolved to '%s' on PATH; "
            "using firefox engine with custom executable_path",
            raw,
            resolved,
        )
        return "firefox", resolved

    logger.warning(
        "Invalid GPTME_BROWSER_ENGINE='%s'; falling back to 'chromium'. "
        "Valid named engines: %s. "
        "Or set to a filesystem path or executable name for a custom binary.",
        raw,
        ", ".join(_VALID_ENGINES),
    )
    return "chromium", None


def _connect_or_launch_browser(
    playwright: Playwright,
    cdp_url: str | None,
    engine: BrowserEngine = "chromium",
    executable_path: str | None = None,
) -> Browser:
    if cdp_url:
        # CDP is only supported for Chromium-based browsers.
        if engine != "chromium":
            logger.warning(
                "CDP connections only support Chromium; ignoring GPTME_BROWSER_ENGINE=%s",
                engine,
            )
        browser = playwright.chromium.connect_over_cdp(cdp_url)
        logger.info("Connected to browser over CDP")
        return browser

    browser_launcher = getattr(playwright, engine)
    launch_kwargs: dict[str, Any] = {}
    if executable_path:
        launch_kwargs["executable_path"] = executable_path
    browser = browser_launcher.launch(**launch_kwargs)
    if executable_path:
        logger.info(
            "Browser launched (engine=%s, executable=%s)", engine, executable_path
        )
    else:
        logger.info("Browser launched (engine=%s)", engine)
    return browser


class BrowserThread:
    def __init__(
        self,
        cdp_url: str | None = None,
        engine: BrowserEngine | None = None,
        executable_path: str | None = None,
    ) -> None:
        self.cdp_url = cdp_url or get_config().get_env("BROWSER_CDP_URL")
        # Borrowing a default context is a process-owner decision. Project
        # or conversation configuration cannot opt in or select that endpoint.
        process_endpoint = os.environ.get("GPTME_BROWSER_CDP_URL") or os.environ.get(
            "BROWSER_CDP_URL"
        )
        self.cdp_use_default_context = bool(
            self.cdp_url
            and self.cdp_url == (cdp_url or process_endpoint)
            and os.environ.get("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", "").lower()
            in {"1", "true", "yes", "on"}
        )

        # Resolve engine: explicit arg > env var > default "chromium".
        legacy_executable = None
        if engine is None:
            raw = (get_config().get_env("BROWSER_ENGINE") or "").strip()
            if raw:
                engine, legacy_executable = _parse_engine_env(raw)
            else:
                engine = "chromium"

        # Explicit path > independent setting > legacy engine-path setting.
        # An explicit engine does not inherit a legacy engine-path choice.
        if executable_path is None:
            executable_path = (
                get_config().get_env("BROWSER_EXECUTABLE_PATH") or ""
            ).strip() or legacy_executable

        self.engine: BrowserEngine = engine
        self.executable_path: str | None = executable_path
        self.queue: Queue[tuple[Command | Action, object]] = Queue()
        self.results: dict[object, tuple[Any, Exception | None]] = {}
        self.lock = Lock()
        self.ready = Event()
        self._init_error: Exception | None = None
        # Session-scoped context for CDP connections — isolates this gptme
        # session from other agents/tabs sharing the same browser. A remote
        # provider may lend us its default context instead; that context is not
        # ours to close.
        self._session_context: BrowserContext | None = None
        self._session_context_owned = True
        # Tabs gptme opened in a borrowed provider context. Disconnecting does
        # not close them, so they are closed explicitly before each disconnect.
        self._borrowed_pages: list[Page] = []
        self.thread = Thread(target=self._run, daemon=True)
        detach_output(self.thread)  # one browser for all conversations
        self.thread.start()
        # Wait for browser to be ready
        if not self.ready.wait(timeout=TIMEOUT):
            raise TimeoutError("Browser failed to start")
        if self._init_error:
            # The thread is still stopping Playwright. A process that exits
            # meanwhile crashes, so let it finish first.
            self.thread.join(timeout=TIMEOUT)
            raise self._init_error

        logger.debug("Browser thread started")

    def _close_borrowed_pages(self) -> None:
        """Close gptme's tabs in a borrowed context before disconnecting.

        Closing a CDP-connected browser only disconnects, so tabs opened in a
        provider's default context would otherwise stay open in its session.
        """
        pages, self._borrowed_pages = self._borrowed_pages, []
        for page in pages:
            try:
                if not page.is_closed():
                    page.close()
            except Exception:
                logger.debug("Error closing borrowed-context tab during cleanup")

    def _run(self):
        playwright: Playwright | None = None
        browser: Browser | None = None

        def launch_browser() -> Exception | None:
            nonlocal playwright, browser
            if playwright is None:
                playwright = sync_playwright().start()
            try:
                self._close_borrowed_pages()
                if browser is not None:
                    try:
                        browser.close()
                        browser = None  # Clear reference after close
                    except Exception:
                        browser = None  # Clear reference even if close fails
                # Drop any session context bound to the old (now dead) connection
                # so we don't open tabs on a stale context after a reconnect.
                if self._session_context is not None:
                    if self._session_context_owned:
                        try:
                            self._session_context.close()
                        except Exception:
                            pass
                    self._session_context = None
                    self._session_context_owned = True
                browser = _connect_or_launch_browser(
                    playwright, self.cdp_url, self.engine, self.executable_path
                )
                # _create_page lazily creates the isolated CDP context inside
                # execute()'s caller scope. Launch/reconnect runs outside that
                # ContextVar scope and must not load the CLI owner's credentials.
                return None
            except Exception as e:
                browser = None  # Ensure browser is None after failed launch
                error: Exception

                install_target = (
                    "chromium-headless-shell"
                    if self.engine == "chromium"
                    else self.engine
                )
                missing_library = re.search(
                    r"error while loading shared libraries: ([^:\s]+)", str(e)
                )
                if missing_library:
                    error = RuntimeError(
                        "The browser needs system libraries that are not installed "
                        f"({missing_library[1]}). On Debian or Ubuntu, run: "
                        + get_browser_deps_command(install_target)
                    )
                elif "executable doesn't exist" in str(e).lower():
                    if self.executable_path:
                        error = RuntimeError(
                            f"Custom browser executable not found: {self.executable_path}. "
                            "Ensure the path exists and is executable."
                        )
                    else:
                        error = RuntimeError(
                            "Browser executable not found. Run: "
                            + get_browser_install_command(install_target)
                        )
                else:
                    error = e
                # A missing browser or library is explained by our own message.
                # Playwright's names a command that pipx and uv don't install.
                logger.error(f"Failed to launch browser: {error}", exc_info=error is e)
                return error

        try:
            # Initial browser launch
            init_error = launch_browser()
            if init_error:
                self._init_error = init_error
                self.ready.set()
                return

            self.ready.set()  # Signal successful init

            while True:
                try:
                    cmd, cmd_id = self.queue.get(timeout=1.0)
                    if cmd == "stop":
                        break

                    # Try to execute command, with retry on connection error
                    command_name = getattr(cmd.func, "__name__", str(cmd.func))
                    max_retries = 2
                    for attempt in range(max_retries):
                        try:
                            result = cmd.func(browser, *cmd.args, **cmd.kwargs)
                            with self.lock:
                                self.results[cmd_id] = (result, None)
                            break  # Success, exit retry loop
                        except Exception as e:
                            if _is_connection_error(e):
                                logger.warning(
                                    f"Connection error in {command_name} (attempt {attempt + 1}/{max_retries}): {e}"
                                )
                                if attempt < max_retries - 1:
                                    # Try to recover by restarting browser
                                    logger.info("Attempting to restart browser...")
                                    restart_error = launch_browser()
                                    if restart_error is None:
                                        logger.info("Browser restarted successfully")
                                        continue  # Retry command
                                    restart_error = RuntimeError(
                                        f"Browser restart failed after connection error in {command_name}: {restart_error}"
                                    )
                                    with self.lock:
                                        self.results[cmd_id] = (None, restart_error)
                                    break  # Exit retry loop immediately
                            else:
                                logger.exception("Unexpected error in browser thread")

                            # Store error and exit retry loop
                            with self.lock:
                                self.results[cmd_id] = (None, e)
                            break
                except Empty:
                    # Timeout on queue.get, continue waiting
                    continue
        except Exception as e:
            logger.exception("Fatal error in browser thread")
            self._init_error = e  # Playwright itself did not start
            self.ready.set()  # Prevent hanging in __init__
            raise
        finally:
            self._close_borrowed_pages()
            # Close session context before browser. A context borrowed from a
            # remote provider belongs to that provider, so only drop the handle.
            if self._session_context is not None:
                if self._session_context_owned:
                    try:
                        self._session_context.close()
                    except Exception:
                        logger.debug("Error closing session context during cleanup")
                self._session_context = None
                self._session_context_owned = True

            # Close browser with isolated error handling
            if browser is not None:
                try:
                    browser.close()
                except Exception as e:
                    if _is_connection_error(e):
                        logger.debug(
                            f"Browser connection already closed during cleanup: {e}"
                        )
                    else:
                        logger.exception("Error closing browser")

            # Stop playwright with isolated error handling
            if playwright is not None:
                try:
                    playwright.stop()
                except Exception:
                    logger.exception("Error stopping playwright")

            logger.info("Browser stopped")

    def execute(self, func: Callable[..., T], *args, **kwargs) -> T:
        if not self.thread.is_alive():
            raise RuntimeError("Browser thread died")

        cmd_id = object()  # unique id
        # Run the command inside a copy of the caller's context so
        # ContextVar-based session state (e.g. the URL host allowlist) set in
        # the calling session reaches checks that execute on this worker
        # thread -- per session, not process-wide.
        ctx = contextvars.copy_context()

        def run_in_context(browser: Any, *call_args: Any, **call_kwargs: Any) -> T:
            return ctx.run(func, browser, *call_args, **call_kwargs)

        self.queue.put((Command(run_in_context, args, kwargs), cmd_id))

        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            with self.lock:
                if cmd_id in self.results:
                    result, error = self.results.pop(cmd_id)
                    if error:
                        raise error
                    logger.info("Browser operation completed")
                    return result
            time.sleep(0.1)  # Prevent busy-waiting

        raise TimeoutError(f"Browser operation timed out after {TIMEOUT}s")

    def stop(self):
        """Stop the browser thread"""
        try:
            self.queue.put(("stop", object()))
            self.thread.join(timeout=TIMEOUT)
        except Exception:
            logger.exception("Error stopping browser thread")
