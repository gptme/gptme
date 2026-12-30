"""Remote CDP endpoints must reuse the provider's existing browser context.

Hosted Chrome providers expose a browser-level WSS endpoint with a default
context already attached. Creating another context can stall, so a one-shot
read must open its tab in the existing context. See gptme#5589.
"""

import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Browser

pytest.importorskip("playwright")

from gptme.tools import _browser_playwright as bp
from gptme.tools import _browser_thread as bt


@pytest.fixture(autouse=True)
def reset_provider_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bp, "_provider_context_lease", None)
    monkeypatch.setattr(bp, "_provider_context_retired", False)


class _FakeResponse:
    ok = True
    headers = {"content-type": "text/markdown; charset=utf-8"}


class _FakePage:
    def __init__(self, *, stall_navigation: bool = False) -> None:
        self.url = "https://example.com/"
        self.closed = False
        self._stall_navigation = stall_navigation
        self.handlers: dict[str, list[Any]] = {}

    def on(self, event: str, handler: Any) -> None:
        self.handlers.setdefault(event, []).append(handler)

    def emit(self, event: str, arg: Any) -> None:
        for handler in self.handlers.get(event, []):
            handler(arg)

    def goto(self, url: str, *args: Any, **kwargs: Any) -> _FakeResponse:
        if self._stall_navigation:
            time.sleep(2)
        self.url = url
        return _FakeResponse()

    def wait_for_load_state(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_default_navigation_timeout(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_extra_http_headers(self, *args: Any, **kwargs: Any) -> None:
        pass

    def text_content(self, *args: Any, **kwargs: Any) -> str:
        return "# Example Domain\n\nThis domain is for use in examples."

    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True


class _FakeContext:
    def __init__(self, *, stall_navigation: bool = False) -> None:
        self.page = _FakePage(stall_navigation=stall_navigation)
        self.pages = [self.page]
        self.handlers: dict[str, list[Any]] = {}
        self.closed = False

    def on(self, event: str, handler: Any) -> None:
        self.handlers.setdefault(event, []).append(handler)

    def add_page(self, page: _FakePage) -> _FakePage:
        self.pages.append(page)
        for handler in self.handlers.get("page", []):
            handler(page)
        return page

    def new_page(self) -> _FakePage:
        return self.page

    def close(self) -> None:
        self.closed = True


class _RemoteBrowser:
    """A provider browser whose extra contexts have no working network path."""

    def __init__(self, context: _FakeContext) -> None:
        self.contexts = [context]
        self.created_contexts: list[_FakeContext] = []
        self.closed = False

    def new_context(self, **kwargs: Any) -> _FakeContext:
        context = _FakeContext(stall_navigation=True)
        self.created_contexts.append(context)
        return context

    def close(self) -> None:
        self.closed = True


class _FakePlaywright:
    def __init__(self, browser: _RemoteBrowser) -> None:
        self.chromium = SimpleNamespace(connect_over_cdp=lambda url: browser)

    def start(self) -> "_FakePlaywright":
        return self

    def stop(self) -> None:
        pass


def test_remote_wss_read_url_reuses_provider_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real worker/retry path must return content instead of timing out."""
    context = _FakeContext()
    browser = _RemoteBrowser(context)
    playwright = _FakePlaywright(browser)
    monkeypatch.setattr(bt, "sync_playwright", lambda: playwright)
    monkeypatch.setattr(bt, "TIMEOUT", 0.5)
    monkeypatch.setattr(bp, "_browser", None)
    monkeypatch.setattr(bp, "_current_page", None)
    monkeypatch.setattr(bp, "_current_context", None)
    monkeypatch.setattr(bp, "_session_owner", None)

    monkeypatch.setenv("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", "1")
    thread = bt.BrowserThread(
        cdp_url="wss://browser.example/devtools/browser/1?token=x"
    )
    monkeypatch.setattr(bp, "_browser", thread)
    try:
        text = bp.read_url("https://example.com/")
    finally:
        thread.stop()

    assert "Example Domain" in text
    assert browser.created_contexts == []
    assert context.page.url == "https://example.com/"
    assert context.page.closed
    assert not context.closed


def test_remote_cdp_without_existing_context_creates_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider that exposes no default context still gets a working tab."""
    browser = SimpleNamespace(contexts=[], new_context=None)
    context = _FakeContext()
    created: list[dict[str, Any]] = []

    def new_context(**options: Any) -> _FakeContext:
        created.append(options)
        return context

    browser.new_context = new_context
    thread = SimpleNamespace(
        cdp_url="wss://browser.example/devtools/browser/1",
        cdp_use_default_context=True,
        _session_context=None,
    )
    monkeypatch.setattr(bp, "_browser", thread)
    monkeypatch.setattr(bp, "_current_page", None)
    monkeypatch.setattr(bp, "_current_context", None)
    monkeypatch.setattr(bp, "_session_owner", None)

    managed = bp._create_page(cast("Browser", browser))

    assert managed.page is context.page
    assert managed._owned_context is None
    assert thread._session_context is context
    assert created == [bp.get_context_options()]


@pytest.mark.parametrize(
    "endpoint",
    ["http://127.0.0.1:9222", "http://192.0.2.1:9222", "http://chrome:9222"],
)
def test_cdp_uses_isolated_context_by_default(
    endpoint: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", raising=False)
    provider_context = _FakeContext()
    browser = _RemoteBrowser(provider_context)
    playwright = _FakePlaywright(browser)
    monkeypatch.setattr(bt, "sync_playwright", lambda: playwright)
    monkeypatch.setattr(bp, "_session_owner", None)
    thread = bt.BrowserThread(cdp_url=endpoint)
    monkeypatch.setattr(bp, "_browser", thread)
    try:
        page = thread.execute(bp._create_page).page
        assert page is browser.created_contexts[0].page
        assert not provider_context.page.closed
    finally:
        thread.stop()
    assert not provider_context.closed


@pytest.mark.parametrize("owned", [False, True], ids=["provider", "local"])
def test_cdp_context_cleanup_after_disconnect(
    monkeypatch: pytest.MonkeyPatch, owned: bool
) -> None:
    from unittest.mock import Mock

    browser = _RemoteBrowser(_FakeContext())
    playwright = _FakePlaywright(browser)
    monkeypatch.setattr(bt, "sync_playwright", lambda: playwright)
    thread = bt.BrowserThread(cdp_url="wss://browser.example/devtools/browser/1")
    first = Mock()
    second = Mock()
    first.close.side_effect = RuntimeError("Context already gone")
    second.close.side_effect = RuntimeError("Context already gone")
    calls = 0

    def read(_browser: "Browser") -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            thread._session_context = first
            thread._session_context_owned = owned
            raise RuntimeError("Target closed")
        assert thread._session_context is None
        thread._session_context = second
        thread._session_context_owned = owned
        return "reconnected"

    try:
        assert thread.execute(read) == "reconnected"
    finally:
        thread.stop()

    assert calls == 2
    assert thread._session_context is None
    assert browser.closed
    for context in (first, second):
        if owned:
            context.close.assert_called_once_with()
        else:
            context.close.assert_not_called()


def _start_cdp_thread(
    monkeypatch: pytest.MonkeyPatch, *, borrowed: bool
) -> tuple[bt.BrowserThread, _RemoteBrowser, _FakeContext]:
    provider_context = _FakeContext()
    browser = _RemoteBrowser(provider_context)
    playwright = _FakePlaywright(browser)
    monkeypatch.setattr(bt, "sync_playwright", lambda: playwright)
    monkeypatch.setattr(bt, "TIMEOUT", 2)
    monkeypatch.setattr(bp, "_current_page", None)
    monkeypatch.setattr(bp, "_current_context", None)
    monkeypatch.setattr(bp, "_session_owner", None)
    if borrowed:
        monkeypatch.setenv("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", "1")
    else:
        monkeypatch.delenv("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", raising=False)
    thread = bt.BrowserThread(cdp_url="wss://browser.example/devtools/browser/1")
    monkeypatch.setattr(bp, "_browser", thread)
    return thread, browser, provider_context


@pytest.mark.parametrize("via_restart", [False, True], ids=["stop", "restart"])
def test_borrowed_context_tab_closed_before_disconnect(
    monkeypatch: pytest.MonkeyPatch, via_restart: bool
) -> None:
    """Disconnecting leaves a borrowed context's tabs open, so close gptme's.

    gptme#5632: a restart or process exit used to orphan the tab in the
    provider's session.
    """
    thread, browser, provider_context = _start_cdp_thread(monkeypatch, borrowed=True)
    managed = thread.execute(bp._create_page)
    page = managed.page
    assert page is provider_context.page
    assert not page.is_closed()
    try:
        if via_restart:
            bp._restart_browser()
        else:
            thread.stop()
    finally:
        thread.stop()

    assert page.is_closed()
    assert browser.closed
    assert not provider_context.closed
    assert thread._borrowed_pages == []


def test_owned_context_cleanup_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    thread, browser, provider_context = _start_cdp_thread(monkeypatch, borrowed=False)
    thread.execute(bp._create_page)
    owned_context = browser.created_contexts[0]
    try:
        thread.stop()
    finally:
        thread.stop()

    assert thread._borrowed_pages == []
    assert owned_context.closed
    assert not provider_context.closed
    assert not provider_context.page.closed


def test_borrowed_context_tab_closed_before_live_connection_relaunch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page-level error can relaunch while the CDP connection is still live.

    This is not a transport-loss simulation: unreachable tabs after a dropped
    websocket cannot be closed through stale Playwright handles.
    """
    thread, _, provider_context = _start_cdp_thread(monkeypatch, borrowed=True)
    page = thread.execute(bp._create_page).page
    calls = 0

    def read(_browser: "Browser") -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Target closed")
        return "reconnected"

    try:
        assert thread.execute(read) == "reconnected"
        assert page.is_closed()
        assert thread._borrowed_pages == []
    finally:
        thread.stop()
    assert not provider_context.closed


def test_borrowed_popup_tabs_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    thread, _, context = _start_cdp_thread(monkeypatch, borrowed=True)
    try:
        page = cast(_FakePage, thread.execute(bp._create_page).page)
        popup = _FakePage()
        nested = _FakePage()
        page.emit("popup", popup)
        popup.emit("popup", nested)
        # A provider tab emits the same context event as a gptme popup, but
        # has no gptme opener. Context-wide tracking would close it wrongly.
        user_tab = context.add_page(_FakePage())
        assert user_tab in context.pages
        thread.stop()
        assert page.is_closed()
        assert popup.is_closed()
        assert nested.is_closed()
        assert not user_tab.is_closed()
        assert not context.closed
    finally:
        thread.stop()


def test_popup_after_browser_detach_is_not_tracked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = _FakePage()
    monkeypatch.setattr(bp, "_browser", None)

    bp._track_borrowed_page(cast(Any, page))

    assert page.handlers == {}
    assert not page.is_closed()


@pytest.mark.parametrize("cleanup", ["stop", "restart", "relaunch"])
def test_borrowed_replacement_tab_closed(
    monkeypatch: pytest.MonkeyPatch, cleanup: str
) -> None:
    thread, _, context = _start_cdp_thread(monkeypatch, borrowed=True)
    monkeypatch.setattr(bp, "_validate_page_url", lambda _url: None)
    monkeypatch.setattr(bp, "_page_snapshot", lambda: "opened")
    first = thread.execute(bp._create_page).page
    monkeypatch.setattr(bp, "_current_page", first)

    def fail_navigation(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Navigation failed")

    monkeypatch.setattr(first, "goto", fail_navigation)
    replacement = _FakePage()
    try:
        with pytest.raises(RuntimeError, match="Failed to navigate"):
            thread.execute(
                lambda _browser: bp._goto_and_snapshot("https://example.com/")
            )
        assert first.is_closed()
        monkeypatch.setattr(context, "new_page", lambda: replacement)
        assert thread.execute(bp._open_page, "https://example.com/") == "opened"
        assert not replacement.is_closed()
        if cleanup == "restart":
            bp._restart_browser()
        elif cleanup == "relaunch":
            calls = 0

            def read(_browser: "Browser") -> str:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("Target closed")
                return "reconnected"

            assert thread.execute(read) == "reconnected"
        else:
            thread.stop()
        assert replacement.is_closed()
        assert not context.closed
    finally:
        thread.stop()


@pytest.fixture
def dedicated_browser(monkeypatch: pytest.MonkeyPatch):
    context = _FakeContext()
    browser = _RemoteBrowser(context)
    thread = SimpleNamespace(
        cdp_url="wss://browser.example/devtools/browser/1",
        cdp_use_default_context=True,
        _session_context=None,
        _session_context_owned=True,
        _borrowed_pages=[],
    )
    monkeypatch.setattr(bp, "_browser", thread)
    monkeypatch.setattr(bp, "_current_page", None)
    monkeypatch.setattr(bp, "_current_context", None)
    monkeypatch.setattr(bp, "_session_owner", None)
    return cast("Browser", browser), thread, context


def test_hosted_context_lease_survives_detach_and_cannot_be_reassigned(
    dedicated_browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, thread, context = dedicated_browser
    monkeypatch.setattr(bp, "_conversation_key", lambda: "owner")
    assert bp._create_page(browser).page is context.page
    # The connection may lose its handle without resetting provider storage.
    thread._session_context = None
    thread._session_context_owned = True
    assert bp._create_page(browser).page is context.page

    monkeypatch.setattr(bp, "_conversation_key", lambda: "other")
    with pytest.raises(RuntimeError, match="cannot be reset or shared"):
        bp._create_page(browser)
    assert not context.closed
    assert thread._session_context is context


def test_hosted_context_explicit_close_does_not_reopen_default(
    dedicated_browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, thread, context = dedicated_browser
    monkeypatch.setattr(bp, "_conversation_key", lambda: "owner")
    assert bp._create_page(browser).page is context.page

    # A close after a disconnect still retires the lease.
    thread._session_context = None
    thread._session_context_owned = True
    assert bp._do_close_page(browser) == "Page closed."
    with pytest.raises(RuntimeError, match="cannot be reset or shared"):
        bp._create_page(browser)
    assert not context.closed


def test_hosted_state_restore_preserves_working_session(
    dedicated_browser, tmp_path
) -> None:
    browser, thread, context = dedicated_browser
    bp._create_page(browser)
    path = tmp_path / "state.json"
    path.write_text('{"cookies": [], "origins": []}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="Restoring browser state on hosted CDP"):
        bp._do_load_browser_state(browser, str(path))
    assert thread._session_context is context
    assert not context.closed


def test_hosted_navigation_cleanup_keeps_owner_lease(
    dedicated_browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, thread, context = dedicated_browser
    monkeypatch.setattr(bp, "_conversation_key", lambda: "owner")
    monkeypatch.setattr(bp, "_validate_page_url", lambda _url: None)
    monkeypatch.setattr(bp, "_page_snapshot", lambda: "opened")
    page = bp._create_page(browser).page
    monkeypatch.setattr(bp, "_current_page", page)

    def fail_navigation(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Navigation failed")

    monkeypatch.setattr(page, "goto", fail_navigation)
    with pytest.raises(RuntimeError, match="Failed to navigate"):
        bp._goto_and_snapshot("https://example.com/")
    assert page.is_closed()
    assert thread._session_context is context
    assert not context.closed

    fresh_page = _FakePage()
    monkeypatch.setattr(context, "new_page", lambda: fresh_page)
    assert bp._open_page(browser, "https://example.com/") == "opened"
    assert bp._current_page is fresh_page
    bt.BrowserThread._close_borrowed_pages(thread)
    assert fresh_page.is_closed()
    assert not context.closed


def test_cdp_workspace_endpoint_cannot_inherit_process_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT", "1")
    monkeypatch.setenv("GPTME_BROWSER_CDP_URL", "wss://dedicated.example/browser")
    monkeypatch.setattr(
        bt,
        "get_config",
        lambda: SimpleNamespace(
            get_env=lambda key: (
                "http://workspace-browser:9222" if key == "BROWSER_CDP_URL" else None
            )
        ),
    )
    browser = _RemoteBrowser(_FakeContext())
    monkeypatch.setattr(bt, "sync_playwright", lambda: _FakePlaywright(browser))
    thread = bt.BrowserThread()
    try:
        assert not thread.cdp_use_default_context
    finally:
        thread.stop()
