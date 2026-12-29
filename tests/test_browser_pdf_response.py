"""Fast, browser-free tests for reading a PDF that the HEAD check missed.

The end-to-end versions in test_browser.py are marked slow, which CI leaves out
of the coverage run, so these pin the same branches with fakes.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip("playwright")

from gptme.tools import (
    _browser_lynx,
)
from gptme.tools import (
    _browser_playwright as bp,
)
from gptme.tools import (
    browser as browser_tool,
)
from gptme.tools._url_safety import PdfResponse

PDF_URL = "https://example.com/download"


def _response(content_type: str, url: str = PDF_URL, ok: bool = True) -> Mock:
    response = Mock()
    response.ok = ok
    response.url = url
    response.headers = {"content-type": content_type}
    return response


def _fake_page(goto) -> Mock:
    managed = Mock()
    managed.page.url = "about:blank"
    managed.page.goto.side_effect = goto
    return managed


@pytest.fixture
def load(monkeypatch):
    """Run ``_load_page`` against a page whose ``goto`` is the given callable."""

    def run(goto, fetch=None):
        managed = _fake_page(goto)
        if fetch is not None:
            managed.page.context.request.get.side_effect = fetch
        monkeypatch.setattr(bp, "_create_page", lambda *a, **k: managed)
        monkeypatch.setattr(bp, "_wait_for_network_idle", lambda page: None)
        monkeypatch.setattr(bp, "_validate_page_url", lambda url: None)
        return managed, bp._load_page(Mock(), PDF_URL)

    return run


def test_pdf_navigation_raises_pdf_response_with_bytes(load):
    answer = Mock(ok=True)
    answer.body.return_value = b"%PDF-1.7 data"
    with pytest.raises(PdfResponse) as raised:
        load(
            lambda url: _response("application/pdf; charset=binary"),
            lambda *a, **k: answer,
        )
    assert raised.value.data == b"%PDF-1.7 data"


def test_download_navigation_is_found_through_the_response_event(load, monkeypatch):
    """A download makes ``goto`` raise; the PDF is only seen by the response listener."""
    handlers: dict = {}
    managed = _fake_page(None)
    managed.page.on.side_effect = lambda name, fn: handlers.setdefault(name, fn)
    request = Mock()
    request.is_navigation_request.return_value = True
    request.frame = managed.page.main_frame

    def goto(url):
        stray = Mock(request=Mock(frame=object()))
        stray.request.is_navigation_request.return_value = True
        handlers["response"](stray)  # another frame: ignored
        pdf = _response("application/pdf")
        pdf.request = request
        handlers["response"](pdf)
        raise RuntimeError("Download is starting")

    managed.page.goto.side_effect = goto
    managed.page.context.request.get.side_effect = RuntimeError("blocked")
    monkeypatch.setattr(bp, "_create_page", lambda *a, **k: managed)
    monkeypatch.setattr(bp, "_validate_page_url", lambda url: None)

    with pytest.raises(PdfResponse) as raised:
        bp._load_page(Mock(), PDF_URL)
    assert raised.value.data is None


@pytest.mark.parametrize(
    ("fetch", "expected"),
    [
        ("ok", b"%PDF-1.7"),
        ("refused", None),
        ("error", None),
    ],
)
def test_pdf_bytes(fetch, expected):
    page = Mock()
    answer = Mock(ok=fetch == "ok")
    answer.body.return_value = b"%PDF-1.7"
    if fetch == "error":
        page.context.request.get.side_effect = RuntimeError("boom")
    else:
        page.context.request.get.return_value = answer
    assert bp._pdf_bytes(page, PDF_URL, bp._monotonic() + 10) == expected


def test_pdf_bytes_gives_up_when_the_budget_is_spent():
    page = Mock()
    assert bp._pdf_bytes(page, PDF_URL, bp._monotonic() - 1) is None
    page.context.request.get.assert_not_called()


def test_read_url_reports_page_errors_for_an_empty_page(monkeypatch):
    monkeypatch.setattr(bp, "_validate_entry_url", lambda url: None)
    monkeypatch.setattr(bp, "_execute_with_retry", lambda *a, **k: ("", False))
    monkeypatch.setitem(
        bp._last_logs,
        bp._conversation_key(),
        {"logs": [], "errors": ["Navigation error: boom"], "url": PDF_URL},
    )
    assert bp.read_url(PDF_URL).startswith(
        f"Error: no text could be read from {PDF_URL}"
    )


def test_read_url_returns_markdown_page_verbatim(monkeypatch):
    monkeypatch.setattr(bp, "_validate_entry_url", lambda url: None)
    monkeypatch.setattr(bp, "_execute_with_retry", lambda *a, **k: ("# Title", True))
    assert bp.read_url(PDF_URL) == "# Title"


def test_tool_read_url_reads_the_pdf_the_page_load_found(monkeypatch):
    monkeypatch.setattr(browser_tool, "_is_pdf_url", lambda url: False)
    monkeypatch.setattr(
        browser_tool,
        "_read_url_with_browser",
        Mock(side_effect=PdfResponse(PDF_URL, b"%PDF-bytes")),
    )
    read_pdf = Mock(return_value="pdf text")
    monkeypatch.setattr(browser_tool, "_read_pdf_url", read_pdf)
    assert browser_tool.read_url(PDF_URL, max_pages=3) == "pdf text"
    read_pdf.assert_called_once_with(PDF_URL, 3, b"%PDF-bytes")


def test_lynx_keeps_pdf_bytes_for_the_pdf_reader():
    result = MagicMock()
    result.stdout = b"%PDF-1.4 binary"
    with (
        patch("gptme.tools._browser_lynx.subprocess.run", return_value=result),
        pytest.raises(PdfResponse) as raised,
    ):
        _browser_lynx.read_url(PDF_URL)
    assert raised.value.data == b"%PDF-1.4 binary"


def test_markdown_document_is_not_mistaken_for_a_pdf(load):
    managed = _fake_page(lambda url: _response("text/markdown; charset=utf-8"))
    managed.page.text_content.return_value = "# Title"
    with (
        patch.object(bp, "_create_page", lambda *a, **k: managed),
        patch.object(bp, "_wait_for_network_idle", lambda page: None),
        patch.object(bp, "_validate_page_url", lambda url: None),
    ):
        assert bp._load_page(Mock(), PDF_URL) == ("# Title", True)


def test_read_url_empty_page_without_errors_is_empty(monkeypatch):
    monkeypatch.setattr(bp, "_validate_entry_url", lambda url: None)
    monkeypatch.setattr(bp, "_execute_with_retry", lambda *a, **k: ("", True))
    monkeypatch.delitem(bp._last_logs, bp._conversation_key(), raising=False)
    assert bp.read_url(PDF_URL) == ""


def test_read_pdf_url_uses_the_bytes_it_is_given():
    import io

    import pypdf

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    with patch.object(browser_tool, "_request_allowlisted") as download:
        result = browser_tool._read_pdf_url(PDF_URL, None, buffer.getvalue())
    download.assert_not_called()
    # The blank page was parsed (empty text), not rejected as unreadable bytes.
    assert result.startswith("Error: PDF appears to be empty")
