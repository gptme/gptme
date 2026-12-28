from unittest.mock import Mock

import pytest

# TODO: we should also test lynx backend
playwright = pytest.importorskip("playwright")

# noreorder
from gptme.tools.browser import (  # fmt: skip
    _available_search_engines,
    click_element,
    close_page,
    fill_element,
    open_page,
    read_page_text,
    read_url,
    scroll_page,
    search,
    snapshot_url,
)


@pytest.mark.slow
def test_read_url_with_links(local_links_page):
    s = read_url(local_links_page)

    # check that "Erik Bjäreholt" is present
    assert "Erik Bjäreholt" in s

    # check that link to activitywatch is present
    assert "https://activitywatch.net/" in s


@pytest.mark.slow
def test_snapshot_url(local_text_page):
    """Test ARIA accessibility snapshot without depending on an external site."""
    snapshot = snapshot_url(local_text_page)

    # Should return non-empty string
    assert snapshot, "Snapshot should not be empty"
    assert len(snapshot) > 50, f"Snapshot too short: {len(snapshot)} chars"

    # Should contain page metadata header
    assert snapshot.startswith("Page: "), "Snapshot should start with page metadata"
    assert f"URL: {local_text_page}" in snapshot, "Snapshot should include current URL"

    # Should contain the local fixture's heading and its ARIA role
    assert "Example Domain" in snapshot, "Should contain the page title/heading"
    assert 'heading "Example Domain" [level=1]' in snapshot, (
        "Should contain ARIA role information"
    )


@pytest.mark.slow
def test_read_url_pdf(local_pdf_url):
    """Test reading PDF content served locally."""
    content = read_url(local_pdf_url)

    # Verify we got text content (not an error message)
    assert not content.startswith("Error:"), f"PDF reading failed: {content}"

    # Verify we got substantial content
    assert len(content) > 500, f"PDF content too short: {len(content)} chars"

    # Verify page markers are present
    assert "--- Page" in content, "Missing page markers in PDF content"

    # Should contain typical academic paper content
    # (avoid being too specific about content as papers may change)
    assert any(
        word in content.lower()
        for word in ["abstract", "introduction", "method", "result"]
    ), "PDF doesn't contain typical academic paper structure"


def test_pdf_url_detection():
    """Test PDF URL detection."""
    # noreorder
    from gptme.tools.browser import _is_pdf_url  # fmt: skip

    # Should detect PDFs by extension
    assert _is_pdf_url("https://example.com/document.pdf")
    assert _is_pdf_url("https://example.com/paper.PDF")
    assert _is_pdf_url("https://arxiv.org/pdf/2410.12361v2.pdf")

    # Should not detect non-PDFs
    assert not _is_pdf_url("https://example.com/page.html")
    assert not _is_pdf_url("https://example.com/")


def test_search_auto_selects_perplexity(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", True)
    monkeypatch.setattr("gptme.tools.browser.browser", None)
    mock = Mock(return_value="perplexity ok")
    monkeypatch.setattr("gptme.tools.browser.search_perplexity", mock)

    result = search("what is gptme")

    assert result == "perplexity ok"
    mock.assert_called_once_with("what is gptme")


def test_search_falls_back_after_failure(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", True)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")
    monkeypatch.setattr(
        "gptme.tools.browser.search_perplexity",
        Mock(return_value="Error: Perplexity timeout"),
    )
    lynx_search = Mock(return_value="google ok")
    monkeypatch.setattr("gptme.tools.browser.search_lynx", lynx_search, raising=False)

    result = search("latest AI news")

    assert result == "google ok"
    lynx_search.assert_called_once_with("latest AI news", "google")


def test_search_rejects_unavailable_engine(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", False)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")

    result = search("query", "perplexity")

    assert result.startswith(
        "Error: Search engine 'perplexity' is not currently available."
    )
    assert "Available engines: google, duckduckgo" in result


def test_search_reports_all_failures(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", True)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")
    monkeypatch.setattr(
        "gptme.tools.browser.search_perplexity",
        Mock(return_value="Error: Perplexity quota exceeded"),
    )

    def fake_lynx(query: str, engine: str) -> str:
        if engine == "google":
            return "Error: Google blocked"
        return "Error: DuckDuckGo blocked"

    monkeypatch.setattr("gptme.tools.browser.search_lynx", fake_lynx, raising=False)

    result = search("query")

    assert result.startswith("Error: All available search backends failed")
    assert "- perplexity: Perplexity quota exceeded" in result
    assert "- google: Google blocked" in result
    assert "- duckduckgo: DuckDuckGo blocked" in result


def test_search_reports_requested_engine_failure(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", False)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")
    monkeypatch.setattr(
        "gptme.tools.browser.search_lynx",
        Mock(return_value="Error: Google blocked"),
        raising=False,
    )

    result = search("query", "google")

    assert result.startswith(
        "Error: The requested search backend 'google' failed for query 'query'."
    )
    assert "- google: Google blocked" in result


def test_search_continues_after_backend_exception(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", True)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")
    monkeypatch.setattr(
        "gptme.tools.browser.search_perplexity",
        Mock(return_value="Error: Perplexity timeout"),
    )

    def fake_lynx(query: str, engine: str) -> str:
        if engine == "google":
            raise RuntimeError("lynx exited 1")
        return "duckduckgo ok"

    monkeypatch.setattr("gptme.tools.browser.search_lynx", fake_lynx, raising=False)

    result = search("query")

    assert result == "duckduckgo ok"


def test_available_search_engines_prioritize_perplexity(monkeypatch):
    monkeypatch.setattr("gptme.tools.browser.has_perplexity", True)
    monkeypatch.setattr("gptme.tools.browser.browser", "lynx")

    assert _available_search_engines() == ["perplexity", "google", "duckduckgo"]


# Error patterns from Perplexity/OpenRouter that indicate quota or auth issues.
# Tests that hit these should skip, not fail (same philosophy as conftest _QUOTA_ERROR_PATTERNS).
_PERPLEXITY_SKIP_PATTERNS = [
    "insufficient_quota",
    "authentication_error",
    "invalid x-api-key",
    "invalid_api_key",
    "rate limit",
    "quota exceeded",
    "billing hard limit",
    "exceeded your current quota",
    "spending limit",
]


def _check_perplexity_skip(results: str, source: str = "Perplexity") -> None:
    """Skip the test if results contain a quota or auth error."""
    if any(p in results.lower() for p in _PERPLEXITY_SKIP_PATTERNS):
        pytest.skip(f"{source} API quota/key issue: {results[:120]}")


@pytest.mark.slow
def test_search_perplexity(monkeypatch):
    """Test Perplexity search with both API types."""
    import os

    # Skip if no API keys available
    has_perplexity = bool(os.getenv("PERPLEXITY_API_KEY"))
    has_openrouter = bool(os.getenv("OPENROUTER_API_KEY"))

    if not (has_perplexity or has_openrouter):
        pytest.skip("No PERPLEXITY_API_KEY or OPENROUTER_API_KEY available")

    # Test the search works
    results = search("what is gptme", "perplexity")
    _check_perplexity_skip(results)
    assert results, "Should get results from Perplexity"
    assert "error" not in results.lower(), f"Got error: {results}"

    # If we have OpenRouter key, test that it works too
    if has_openrouter and not has_perplexity:
        # Clear Perplexity key to force OpenRouter usage
        monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
        results2 = search("what is gptme", "perplexity")
        _check_perplexity_skip(results2, source="OpenRouter/Perplexity")
        assert results2, "Should get results from OpenRouter"
        assert "error" not in results2.lower(), f"Got error: {results2}"


@pytest.mark.slow
def test_pdf_max_pages_default(local_pdf_url):
    """Test that PDF reading respects default max_pages limit."""
    # This PDF has 12 pages, so with default max_pages=10, we should see truncation note
    content = read_url(local_pdf_url)

    assert "--- Page 10 ---" in content
    assert "--- Page 11 ---" not in content
    assert "pages. Showing first" in content, "Missing truncation note"
    assert "max_pages=" in content, "Missing hint about max_pages parameter"


@pytest.mark.slow
def test_pdf_max_pages_custom(local_pdf_url):
    """Test PDF reading with custom max_pages parameter."""
    # Read only first 2 pages
    content = read_url(local_pdf_url, max_pages=2)

    # Should have Page 1 (required)
    assert "--- Page 1 ---" in content, "Page 1 should be present"

    # Should NOT have Page 3 or higher (the key test for max_pages)
    assert "--- Page 3 ---" not in content, (
        "Page 3 should NOT be present with max_pages=2"
    )
    assert "--- Page 4 ---" not in content, (
        "Page 4 should NOT be present with max_pages=2"
    )

    # Should have truncation note
    assert "pages. Showing first" in content, "Missing truncation note"
    assert "max_pages=" in content, "Missing hint about max_pages parameter"


@pytest.mark.slow
def test_pdf_vision_hint(local_pdf_url):
    """Test that PDF output includes vision-based reading hint."""
    content = read_url(local_pdf_url)

    # Should include vision fallback hint
    assert "vision" in content.lower(), "Missing vision-based reading hint"
    assert "garbled" in content.lower() or "incomplete" in content.lower(), (
        "Missing context for when to use vision"
    )


@pytest.mark.slow
def test_read_url_pdf_when_head_is_refused(local_pdf_head_refused_url):
    """A server that refuses HEAD but serves a PDF to GET must still be read as a PDF."""
    content = read_url(local_pdf_head_refused_url)

    assert "--- Page 1 ---" in content
    assert "Abstract introduction" in content


@pytest.mark.slow
def test_read_url_pdf_found_by_page_load(local_pdf_head_refused_url, monkeypatch):
    """When the HEAD check says "not a PDF", the page load still finds the PDF."""
    monkeypatch.setattr("gptme.tools.browser._is_pdf_url", lambda url: False)

    content = read_url(local_pdf_head_refused_url, max_pages=2)

    assert "--- Page 1 ---" in content
    assert "--- Page 3 ---" not in content


@pytest.mark.slow
def test_read_url_pdf_only_browsers_may_read(local_browsers_only_pdf_url):
    """The PDF is fetched with the browser's cookies and user agent."""
    content = read_url(local_browsers_only_pdf_url)

    assert "--- Page 3 ---" in content


@pytest.mark.slow
def test_read_url_slow_pdf_does_not_block_the_browser(
    local_slow_pdf_url, local_text_page, monkeypatch
):
    """A PDF that stalls in the browser is fetched outside it instead."""
    from gptme.tools import _browser_playwright

    monkeypatch.setattr(_browser_playwright, "_PDF_WAIT", 0.5)
    assert "--- Page 3 ---" in read_url(local_slow_pdf_url)
    assert "Example Domain" in read_url(local_text_page)


@pytest.mark.slow
def test_read_url_does_not_use_up_a_one_time_link(local_one_time_page_url):
    assert "Address confirmed" in read_url(local_one_time_page_url)


@pytest.mark.slow
def test_read_url_pdf_from_an_allowed_host(local_browsers_only_pdf_url):
    from gptme.tools._url_safety import _allow_hosts_var

    token = _allow_hosts_var.set(["127.0.0.1"])
    try:
        assert "--- Page 3 ---" in read_url(local_browsers_only_pdf_url)
    finally:
        _allow_hosts_var.reset(token)


@pytest.mark.slow
def test_read_url_pdf_redirected_to_a_blocked_host(local_pdf_url, monkeypatch):
    """A download doesn't change page.url, so its own address must be checked."""
    from gptme.tools import _browser_playwright

    checked = []

    def validate(url):
        checked.append(url)
        if url.endswith("/file"):
            raise ValueError("host not allowed")

    monkeypatch.setattr("gptme.tools.browser._is_pdf_url", lambda url: False)
    monkeypatch.setattr(_browser_playwright, "_validate_page_url", validate)
    with pytest.raises(ValueError, match="host not allowed"):
        read_url(local_pdf_url)
    assert local_pdf_url in checked


@pytest.mark.slow
def test_read_url_download_is_not_empty(local_download_head_refused_url):
    """A URL that starts a download gives a message, not an empty string."""
    content = read_url(local_download_head_refused_url)

    assert content.startswith("Error:")
    assert "Download is starting" in content


@pytest.mark.slow
def test_open_page(local_text_page):
    """Test opening a local page for interactive browsing."""
    snapshot = open_page(local_text_page)

    # Should return ARIA snapshot with metadata
    assert snapshot, "Snapshot should not be empty"
    assert snapshot.startswith("Page: "), "Should include page metadata header"
    assert f"URL: {local_text_page}" in snapshot, "Should include current URL"
    assert "Example Domain" in snapshot, "Should contain the page title"


@pytest.mark.slow
def test_click_element(local_text_page):
    """Test clicking an element on an open page."""
    # The local page has a link
    open_page(local_text_page)

    # Click the link using CSS selector (more reliable than text matching)
    snapshot = click_element("a")
    assert snapshot, "Click should return a valid snapshot"


@pytest.mark.slow
def test_scroll_page(local_text_page):
    """Test scrolling the current page."""
    open_page(local_text_page)

    # Scroll down — should return valid snapshot
    snapshot = scroll_page("down", 300)
    assert snapshot, "Scroll should return a valid snapshot"


@pytest.mark.slow
def test_fill_element(local_form_page):
    """Test filling a form field on an open page."""
    open_page(local_form_page)

    # Fill the search input (name="q" matches the local fixture's HTML)
    snapshot = fill_element("input[name='q']", "gptme test")
    assert snapshot, "Fill should return a valid snapshot"
    assert "gptme test" in snapshot, "Snapshot should reflect filled value"


def test_click_without_open_page():
    """Test that click_element fails gracefully without open_page."""
    close_page()  # Ensure no page is open
    with pytest.raises(RuntimeError, match="No page is open"):
        click_element("#some-button")


def test_fill_without_open_page(monkeypatch):
    """Test that fill_element fails gracefully without open_page."""
    monkeypatch.setenv("GPTME_COMPUTER_CONFIRM_SENSITIVE", "1")
    close_page()  # Ensure no page is open
    with pytest.raises(RuntimeError, match="No page is open"):
        fill_element("#some-input", "value")


def test_fill_with_open_page_checks_sensitive_gate(monkeypatch):
    """Test that fill_element checks the gate once a page is open."""
    from gptme.tools import _browser_playwright

    monkeypatch.setenv("GPTME_COMPUTER_CONFIRM_SENSITIVE", "true")
    monkeypatch.setattr(_browser_playwright, "_current_page", object())
    with pytest.raises(ValueError, match="GPTME_COMPUTER_CONFIRM_SENSITIVE"):
        _browser_playwright.fill_element("#some-input", "value")


def test_scroll_without_open_page():
    """Test that scroll_page fails gracefully without open_page."""
    close_page()  # Ensure no page is open
    with pytest.raises(RuntimeError, match="No page is open"):
        scroll_page("down", 300)


@pytest.mark.slow
def test_read_page_text(local_text_page):
    """Test reading text content of the current interactive page."""
    open_page(local_text_page)

    text = read_page_text()
    assert text, "Text content should not be empty"
    assert "Example Domain" in text, "Should contain the page heading"
    assert "This domain is for use in documentation examples." in text, (
        "Should contain the fixture paragraph"
    )


def test_read_page_text_without_open_page():
    """Test that read_page_text fails gracefully without open_page."""
    close_page()  # Ensure no page is open
    with pytest.raises(RuntimeError, match="No page is open"):
        read_page_text()


def test_snapshot_page_uses_retry_wrapper(monkeypatch):
    """Test that snapshot_page routes current-page reads through retry wrapper."""
    from gptme.tools import _browser_playwright

    calls = []

    def fake_execute_with_retry(func, *args, **kwargs):
        calls.append((func, args, kwargs))
        return func(Mock())

    monkeypatch.setattr(_browser_playwright, "_current_page", object())
    monkeypatch.setattr(_browser_playwright, "_page_snapshot", lambda: "snapshot")
    monkeypatch.setattr(
        _browser_playwright, "_execute_with_retry", fake_execute_with_retry
    )

    assert _browser_playwright.snapshot_page() == "snapshot"
    assert calls == [(_browser_playwright._snapshot_current_page, (), {})]


def test_get_current_url_uses_retry_wrapper(monkeypatch):
    """Test that get_current_url routes current-page reads through retry wrapper."""
    from gptme.tools import _browser_playwright

    calls = []
    page = Mock(url="data:text/html,current-url-fixture")

    def fake_execute_with_retry(func, *args, **kwargs):
        calls.append((func, args, kwargs))
        return func(Mock())

    monkeypatch.setattr(_browser_playwright, "_current_page", page)
    monkeypatch.setattr(
        _browser_playwright, "_execute_with_retry", fake_execute_with_retry
    )

    assert _browser_playwright.get_current_url() == "data:text/html,current-url-fixture"
    assert calls == [(_browser_playwright._get_current_url, (), {})]


def test_scroll_invalid_amount():
    """Test that scroll_page raises ValueError for non-positive amount."""
    # Argument validation runs before page-state check, so no browser needed
    with pytest.raises(ValueError, match="amount must be positive"):
        scroll_page("down", -100)
    with pytest.raises(ValueError, match="amount must be positive"):
        scroll_page("down", 0)


# ---------------------------------------------------------------------------
# Engine / executable-path parsing (no browser launch required)
# ---------------------------------------------------------------------------


def test_parse_engine_named_chromium():
    """Named engine 'chromium' → (chromium, None)."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("chromium")
    assert engine == "chromium"
    assert path is None


def test_parse_engine_named_firefox():
    """Named engine 'firefox' → (firefox, None)."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("firefox")
    assert engine == "firefox"
    assert path is None


def test_parse_engine_named_case_insensitive():
    """Named engines match case-insensitively."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("Firefox")
    assert engine == "firefox"
    assert path is None

    engine, path = _parse_engine_env("CHROMIUM")
    assert engine == "chromium"
    assert path is None


def test_parse_engine_absolute_path():
    """Absolute path → firefox engine with that executable_path."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("/usr/local/bin/camoufox")
    assert engine == "firefox"
    assert path == "/usr/local/bin/camoufox"


def test_parse_engine_relative_path():
    """Path containing '/' but not absolute → firefox engine with that path."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("./custom-firefox")
    assert engine == "firefox"
    assert path == "./custom-firefox"


def test_parse_engine_executable_on_path():
    """Executable name on $PATH is resolved and used as custom executable."""
    import shutil

    from gptme.tools._browser_thread import _parse_engine_env

    # git is required to check out the repo, so it's guaranteed to be on
    # PATH wherever this test runs (unlike e.g. "python3", which is not the
    # interpreter name on Windows)
    engine, path = _parse_engine_env("git")
    assert engine == "firefox"
    assert path == shutil.which("git")


def test_parse_engine_invalid_falls_back_to_chromium():
    """Unrecognised value that isn't a path → (chromium, None) with a warning."""
    from gptme.tools._browser_thread import _parse_engine_env

    engine, path = _parse_engine_env("nonexistent-browser-xyz")
    assert engine == "chromium"
    assert path is None
