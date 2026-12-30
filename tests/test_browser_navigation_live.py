"""Offline public-wrapper navigation with real Chromium and synthetic auth only."""

from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

pytest.importorskip("playwright")

from playwright.sync_api import sync_playwright

from gptme.tools import _browser_playwright as pw
from gptme.tools import _browser_thread as bt
from gptme.tools import browser as tool
from gptme.tools._url_safety import set_session_allow_hosts


@pytest.fixture
def auth_server() -> Iterator[tuple[str, list[tuple[str, str, str]]]]:
    requests: list[tuple[str, str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/favicon.ico":
                requests.append(
                    (
                        self.path,
                        self.headers.get("Host", ""),
                        self.headers.get("Cookie", ""),
                    )
                )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            if self.path == "/login":
                self.send_header(
                    "Set-Cookie", "fixture_auth=live; Path=/; SameSite=Lax"
                )
            self.end_headers()
            body = "<title>Account</title><a href='/account'>Account</a>"
            if self.path == "/login":
                body += "<script>localStorage.setItem('fixture_auth', 'live')</script>"
            body += "<p id='state'></p><script>document.querySelector('#state').textContent = localStorage.getItem('fixture_auth') || 'no local auth'</script>"
            self.wfile.write(body.encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture
def live_browser(monkeypatch: pytest.MonkeyPatch) -> Iterator[bt.BrowserThread]:
    with sync_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.exists():
            candidates = sorted(
                Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome")
            )
            if not candidates:
                pytest.skip("Playwright Chromium not installed")
            executable = candidates[-1]
    # No production profile, configured state file, CDP endpoint or browser instance.
    # Preserve real storage-state override handling, but exclude all inherited
    # environment/chat/project/user browser settings (including bare CDP URLs).
    monkeypatch.setattr(
        bt, "get_config", lambda: SimpleNamespace(get_env=lambda key: None)
    )
    monkeypatch.setattr(bt, "_override_storage_state", None)
    monkeypatch.setattr(pw, "_browser", None)
    monkeypatch.setattr(pw, "_current_page", None)
    monkeypatch.setattr(pw, "_current_context", None)
    monkeypatch.setattr(tool, "browser", "playwright")

    worker = bt.BrowserThread(engine="chromium", executable_path=str(executable))
    monkeypatch.setattr(pw, "_browser", worker)
    try:
        yield worker
    finally:
        if worker.thread.is_alive():
            worker.execute(pw._do_close_page)
            worker.stop()
        set_session_allow_hosts(None)


@pytest.mark.slow
def test_public_direct_navigation_retains_live_auth(
    auth_server: tuple[str, list[tuple[str, str, str]]],
    live_browser: bt.BrowserThread,
) -> None:
    base, requests = auth_server
    tool.open_page(base + "/login")
    # Same-tab link is the control; then navigate directly via the public wrapper.
    tool.click_element("a")
    assert "live" in tool.read_page_text()
    snapshot = tool.open_page(base + "/direct-account")
    assert "live" in snapshot
    assert requests[-1][0] == "/direct-account"
    assert "fixture_auth=live" in requests[-1][2]

    def state(browser: object) -> str | None:
        assert pw._current_page is not None
        return pw._current_page.evaluate("localStorage.getItem('fixture_auth')")

    assert live_browser.execute(state) == "live"
    tool.close_page()
    tool.open_page(base + "/fresh-account")
    assert requests[-1][2] == ""
    assert live_browser.execute(state) is None


@pytest.mark.slow
def test_public_navigation_keeps_origin_isolation_and_host_policy(
    auth_server: tuple[str, list[tuple[str, str, str]]],
    live_browser: bt.BrowserThread,
) -> None:
    base, requests = auth_server
    other = base.replace("127.0.0.1", "localhost")
    set_session_allow_hosts(["127.0.0.1"])
    tool.open_page(base + "/login")
    count = len(requests)
    with pytest.raises(ValueError, match="allowed-hosts"):
        tool.open_page(other + "/blocked")
    assert len(requests) == count
    # Rejected entry URLs do not destroy the previous working session.
    assert "live" in tool.open_page(base + "/still-authenticated")
    assert "fixture_auth=live" in requests[-1][2]

    set_session_allow_hosts(["127.0.0.1", "localhost"])
    assert "no local auth" in tool.open_page(other + "/other-origin")
    assert requests[-1][2] == ""
    assert "live" in tool.open_page(base + "/original-origin")
    assert "fixture_auth=live" in requests[-1][2]


@pytest.mark.slow
def test_public_restart_drops_unsaved_live_auth(
    auth_server: tuple[str, list[tuple[str, str, str]]],
    live_browser: bt.BrowserThread,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, requests = auth_server
    tool.open_page(base + "/login")
    pw._restart_browser()
    replacement = bt.BrowserThread(
        engine="chromium", executable_path=live_browser.executable_path
    )
    monkeypatch.setattr(pw, "_browser", replacement)
    try:
        assert "no local auth" in tool.open_page(base + "/new-session")
        assert requests[-1][2] == ""
    finally:
        replacement.execute(pw._do_close_page)
        replacement.stop()


@pytest.mark.slow
def test_public_explicit_load_replaces_live_auth(
    auth_server: tuple[str, list[tuple[str, str, str]]],
    live_browser: bt.BrowserThread,
    tmp_path: Path,
) -> None:
    base, requests = auth_server
    tool.open_page(base + "/login")
    missing = tmp_path / "missing.json"
    # Invalid-load retention beyond missing files belongs to #4646.
    with pytest.raises(FileNotFoundError):
        tool.load_browser_state(str(missing))
    assert "live" in tool.open_page(base + "/retained")
    assert "fixture_auth=live" in requests[-1][2]
    saved = tmp_path / "saved.json"
    tool.save_browser_state(str(saved))
    tool.close_page()
    assert "no local auth" in tool.open_page(base + "/fresh")
    assert requests[-1][2] == ""
    tool.load_browser_state(str(saved))
    assert "live" in tool.open_page(base + "/restored")
    assert "fixture_auth=live" in requests[-1][2]
    empty = tmp_path / "empty.json"
    empty.write_text('{"cookies": [], "origins": []}')
    tool.load_browser_state(str(empty))
    assert "no local auth" in tool.open_page(base + "/replaced")
    assert requests[-1][2] == ""


@pytest.mark.slow
def test_public_navigation_failure_discards_owned_context(
    auth_server: tuple[str, list[tuple[str, str, str]]],
    live_browser: bt.BrowserThread,
) -> None:
    base, requests = auth_server
    tool.open_page(base + "/login")

    def abort_navigation(browser) -> None:
        assert pw._current_page is not None
        pw._current_page.route("**/failure", lambda route: route.abort())

    live_browser.execute(abort_navigation)
    with pytest.raises(RuntimeError, match="Failed to navigate"):
        tool.open_page(base + "/failure")
    assert "no local auth" in tool.open_page(base + "/after-failure")
    assert requests[-1][2] == ""


@pytest.fixture
def polling_server() -> Iterator[str]:
    """A page that never reaches network idle: it polls fetch every 100ms."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            if self.path == "/":
                self.wfile.write(
                    b"<title>Poll</title><p>polling page loaded</p>"
                    b"<script>setInterval(() => fetch('/ping'), 100)</script>"
                )
            else:
                self.wfile.write(b"pong")

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.slow
def test_read_url_returns_page_that_never_reaches_network_idle(
    polling_server: str,
    live_browser: bt.BrowserThread,
) -> None:
    """gptme/gptme#5126 defect 9: goto + networkidle used Playwright's 30s
    defaults, longer than the browser thread's TIMEOUT, so a polling page
    always raised TimeoutError and left the worker busy for the next call."""
    import time

    set_session_allow_hosts(["127.0.0.1"])
    start = time.monotonic()
    content = pw.read_url(polling_server)
    assert "polling page loaded" in content
    assert time.monotonic() - start < bt.TIMEOUT
    # The worker is free again: a second read must not time out either.
    assert "polling page loaded" in pw.read_url(polling_server)


@pytest.mark.slow
@pytest.mark.parametrize("read", ["read_url", "open_page", "aria_snapshot"])
def test_page_filled_by_a_script_after_load(
    read: str, live_browser: bt.BrowserThread
) -> None:
    """open_page and snapshot_url returned "Loading" where read_url had the text."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"<title>Prices</title><p id='p'>Loading</p><script>setTimeout(() => {"
                b"document.getElementById('p').textContent = 'kettle ' + 17 * 21"
                b"}, 300)</script>"
            )

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    set_session_allow_hosts(["127.0.0.1"])
    try:
        content = getattr(pw, read)(f"http://127.0.0.1:{server.server_port}/")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert "kettle 357" in content


@pytest.fixture
def stalled_load_server() -> Iterator[str]:
    """A page whose load event is held open by an image that never finishes."""
    from threading import Event

    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<title>Stall</title><p>stalled page body</p><img src='/slow.png'>"
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", "100000")
            self.end_headers()
            release.wait(40)  # far past the browser thread's TIMEOUT

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.slow
def test_read_url_stops_waiting_for_a_stalled_load_before_worker_timeout(
    stalled_load_server: str,
    live_browser: bt.BrowserThread,
) -> None:
    """With Playwright's 30s default, goto() outlived the worker's TIMEOUT on a
    page whose load event never fires; the navigation timeout must end it first."""
    import time

    set_session_allow_hosts(["127.0.0.1"])
    start = time.monotonic()
    pw.read_url(stalled_load_server)
    assert time.monotonic() - start < bt.TIMEOUT


@pytest.fixture
def sse_server() -> Iterator[tuple[str, list[str]]]:
    """A page that opens an EventSource; the stream is refused unless the
    request's Accept asks for text/event-stream, like the hosted SSE endpoint."""
    accepts: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/events":
                accept = self.headers.get("Accept", "")
                accepts.append(accept)
                if "text/event-stream" not in accept:
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = b"data: hello\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = (
                b"<title>SSE</title><p id='status'>sse-pending</p><script>"
                b"const es = new EventSource('/events');"
                b"es.onopen = () => { document.querySelector('#status').textContent = 'sse-open'; es.close(); };"
                b"es.onerror = () => { document.querySelector('#status').textContent = 'sse-error'; es.close(); };"
                b"</script>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", accepts
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.slow
def test_public_open_page_keeps_eventsource_accept(
    sse_server: tuple[str, list[str]],
    live_browser: bt.BrowserThread,
) -> None:
    """gptme/gptme#5689: open_page() must not override the page's EventSource
    Accept header, or hosted SSE endpoints answer 401 and the stream never opens."""
    base, accepts = sse_server

    def wait_for_stream(browser: object) -> None:
        assert pw._current_page is not None
        pw._current_page.wait_for_function(
            "document.querySelector('#status').textContent === 'sse-open'",
            timeout=15_000,
        )

    tool.open_page(base + "/app")
    live_browser.execute(wait_for_stream)
    assert accepts, "page never requested the SSE endpoint"
    assert "text/event-stream" in accepts[-1]
