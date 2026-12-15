"""The browser tool must not import playwright until a browser function runs.

Every chat loads the browser tool module, so importing ``playwright.sync_api``
eagerly costs ~75 ms of startup even for runs that never open a page
(gptme/gptme#6316).
"""

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("playwright")


def test_importing_browser_tool_does_not_import_playwright():
    code = textwrap.dedent(
        """
        import sys
        import gptme.tools.browser as b
        assert b.browser == "playwright", b.browser
        loaded = sorted(
            m for m in sys.modules
            if m.startswith("playwright") or m == "gptme.tools._browser_playwright"
        )
        print(loaded)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_lazy_playwright_stub_dispatches_to_backend(monkeypatch):
    from gptme.tools import _browser_playwright, browser

    calls = []

    def fake_read_url(url, *args, **kwargs):
        calls.append((url, args, kwargs))
        return "page text"

    monkeypatch.setattr(_browser_playwright, "read_url", fake_read_url)
    stub = browser._lazy_playwright("read_url")

    assert stub.__name__ == "read_url"
    assert stub("https://example.com", timeout=5) == "page text"
    assert calls == [("https://example.com", (), {"timeout": 5})]
