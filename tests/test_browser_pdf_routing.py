"""Read HTML wrappers and raw GitHub PDFs without trusting the URL suffix."""

from unittest.mock import Mock

import pytest
import requests
from conftest import _serve_local_resource, make_text_pdf

from gptme.tools import browser


@pytest.mark.slow
def test_read_html_page_with_pdf_suffix():
    if not browser.browser:
        pytest.skip("No browser installed")
    try:
        with _serve_local_resource(
            b"<html><body><main><h1>About this file</h1></main></body></html>",
            "text/html; charset=utf-8",
        ) as url:
            result = browser.read_url(url + "/wiki/File:Report.pdf")
        assert "About this file" in result
        assert "Error reading PDF" not in result
    finally:
        if browser.browser == "playwright":
            from gptme.tools import _browser_playwright

            _browser_playwright._restart_browser()


@pytest.mark.slow
def test_read_github_pdf_fetches_raw_file(monkeypatch):
    """Route actual HTTP requests locally while retaining the GitHub input URL."""
    request = requests.Session.request
    seen = []
    with _serve_local_resource(make_text_pdf(2), "application/pdf") as local_url:

        def local_request(self, method, url, **kwargs):
            seen.append((method, url))
            # A GitHub blob view serves HTML, while its raw endpoint serves the PDF.
            if "/blob/" in url:
                response = requests.Response()
                response.status_code = 200
                response.headers["Content-Type"] = "text/html"
                response._content = b"<html>GitHub file view</html>"
                response.url = url
                return response
            return request(self, method, local_url, **kwargs)

        monkeypatch.setattr(requests.Session, "request", local_request)
        result = browser.read_url(
            "https://github.com/o/r/blob/master/paper.pdf", max_pages=1
        )
    assert "--- Page 1 ---" in result
    assert "Showing first 1 pages" in result
    assert seen == [
        ("HEAD", "https://github.com/o/r/raw/master/paper.pdf"),
        ("GET", "https://github.com/o/r/raw/master/paper.pdf"),
    ]


@pytest.mark.parametrize(
    "content_type", ["text/html", "text/plain; charset=utf-8", "application/xhtml+xml"]
)
def test_content_type_overrides_pdf_suffix(monkeypatch, content_type):
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = content_type
    monkeypatch.setattr(browser, "_request_allowlisted", Mock(return_value=response))
    assert not browser._is_pdf_url("https://example.com/wiki/File:Report.pdf")


@pytest.mark.parametrize(
    ("status", "content_type"),
    [
        (200, ""),
        (200, "application/octet-stream"),
        (200, "binary/octet-stream"),
        (200, "application/x-download"),
        (200, "application/force-download"),
        (200, "application/x-pdf"),
        (405, "text/html"),
    ],
)
def test_pdf_suffix_when_head_is_inconclusive(monkeypatch, status, content_type):
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = content_type
    monkeypatch.setattr(browser, "_request_allowlisted", Mock(return_value=response))
    assert browser._is_pdf_url("https://example.com/paper.pdf")


@pytest.mark.parametrize(
    "error",
    [requests.RequestException("HEAD unavailable"), RuntimeError("Too many redirects")],
)
@pytest.mark.parametrize("suffix", [".pdf", ".html"])
def test_pdf_suffix_when_head_fails(monkeypatch, error, suffix):
    monkeypatch.setattr(
        browser,
        "_request_allowlisted",
        Mock(side_effect=error),
    )
    assert browser._is_pdf_url(f"https://example.com/paper{suffix}") is (
        suffix == ".pdf"
    )
