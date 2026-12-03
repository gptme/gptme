"""Remote CDP endpoints must reuse the provider's existing browser context.

Hosted Chrome providers expose a browser-level WSS endpoint with a default
context already attached. Creating another context can stall, so a one-shot
read must open its tab in the existing context. See gptme#5589.
"""

import time
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("playwright")

from gptme.tools import _browser_playwright as bp
from gptme.tools import _browser_thread as bt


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

    managed = bp._create_page(browser)

    assert managed.page is context.page
    assert managed._owned_context is None
    assert thread._session_context is context
    assert created == [bp.get_context_options()]
