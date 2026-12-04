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
    headers = {"content-type": "text/markdown; charset=utf-8"}


class _FakePage:
    def __init__(self, *, stall_navigation: bool = False) -> None:
        self.url = "https://example.com/"
        self.closed = False
        self._stall_navigation = stall_navigation

    def on(self, *args: Any, **kwargs: Any) -> None:
        pass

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

    def close(self) -> None:
        self.closed = True


class _FakeContext:
    def __init__(self, *, stall_navigation: bool = False) -> None:
        self.page = _FakePage(stall_navigation=stall_navigation)
        self.closed = False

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
    ("endpoint", "remote"),
    [
        (None, False),
        ("   ", False),
        ("chrome", False),
        ("http:///devtools", False),
        ("http://127.0.0.1:9222", False),
        ("[::1]:9222", False),
        ("http://browser.localhost:9222", False),
        ("http://192.0.2.1:9222", True),
        ("wss://browser.example/devtools/browser/1", True),
    ],
)
def test_cdp_context_policy_classifies_endpoint(
    endpoint: str | None, remote: bool
) -> None:
    assert bt._is_remote_cdp_endpoint(endpoint) is remote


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


@pytest.fixture
def dedicated_browser(monkeypatch: pytest.MonkeyPatch):
    context = _FakeContext()
    browser = _RemoteBrowser(context)
    thread = SimpleNamespace(
        cdp_url="wss://browser.example/devtools/browser/1",
        _session_context=None,
        _session_context_owned=True,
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
    assert thread._session_context is context
    assert not context.closed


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
