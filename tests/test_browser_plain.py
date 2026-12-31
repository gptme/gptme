"""Reading a page with nothing but what gptme installs."""

import gzip
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from gptme.tools import _browser_plain as plain
from gptme.tools import browser
from gptme.tools._url_safety import set_session_allow_hosts

PAGE = """<html><head><title>Notes</title><style>p {}</style></head><body>
<script src="/app.js"></script><h1>Release notes</h1>
<p>Version 1.2 is out. See the <a href="download">download page</a> and
<a href="#top">the top</a>. It has many improvements that are worth reading about.</p>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200, **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        path = self.path
        if path == "/page":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/gzip":
            self._send(
                gzip.compress(PAGE.encode()), "text/html", Content_Encoding="gzip"
            )
        elif path == "/latin1":
            self._send("Blåbärssylt".encode("latin-1"), "text/plain; charset=latin-1")
        elif path == "/json":
            self._send(b'{"version": "1.2"}', "application/json")
        elif path == "/pdf":
            self._send(b"%PDF-1.4", "application/pdf")
        elif path == "/binary":
            self._send(b"\x00\x01", "application/zip")
        elif path == "/untyped-pdf":
            self._send(b"%PDF-1.4 text only", "")
        elif path == "/untyped-utf16":
            self._send("Blåbär".encode("utf-16"), "")
        elif path == "/missing":
            self._send(b"no such page", "text/plain", 404)
        elif path == "/large":
            self._send(b"a" * 4000, "text/plain")
        elif path == "/redirect":
            # The same server under its address, which the client asked by name.
            target = f"http://127.0.0.1:{self.headers['Host'].split(':')[1]}/json"
            self._send(b"", "text/plain", 302, Location=target)
        elif path == "/bounce":
            # localhost/bounce -> 127.0.0.1/bounce -> localhost/json
            host, port = self.headers["Host"].split(":")
            other = "localhost/json" if host == "127.0.0.1" else "127.0.0.1/bounce"
            name, to = other.split("/")
            self._send(b"", "text/plain", 302, Location=f"http://{name}:{port}/{to}")
        elif path in ("/endless", "/endless-pdf"):
            self.send_response(200)
            kind = "application/pdf" if path.endswith("pdf") else "text/plain"
            self.send_header("Content-Type", kind)
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"tick\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

    do_HEAD = do_GET


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://localhost:{server.server_port}"
    server.shutdown()


@pytest.fixture(autouse=True)
def no_backend(monkeypatch):
    """Neither Playwright nor lynx, and no proxy between us and the test server."""
    monkeypatch.setattr(browser, "browser", None)
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")


@pytest.mark.parametrize("path", ["/page", "/gzip"])
def test_page_becomes_markdown_with_links_that_can_be_followed(site, path):
    text = browser.read_url(site + path)

    assert text.startswith("# Notes\n")
    assert "# Release notes" in text
    assert f"[download page]({site}/download)" in text
    assert "[the top](#top)" in text
    assert "p {}" not in text


def test_declared_charset_is_used(site):
    assert browser.read_url(site + "/latin1") == "Blåbärssylt"


def test_json_is_left_as_it_is(site):
    assert browser.read_url(site + "/json") == '{"version": "1.2"}'


def test_binary_is_refused_with_a_way_on(site):
    with pytest.raises(RuntimeError, match="application/zip.*shell tool"):
        browser.read_url(site + "/binary")


def test_a_pdf_without_a_content_type_is_not_read_as_text(site):
    with pytest.raises(RuntimeError, match="is a binary file"):
        browser.read_url(site + "/untyped-pdf")


def test_utf16_without_a_content_type_is_text(site):
    assert browser.read_url(site + "/untyped-utf16") == "Blåbär"


def test_a_broken_base_address_does_not_lose_the_page():
    html = '<base href="http://[broken"><p>Readable <a href="/x">link</a></p>'
    text = plain._html_to_text(html, "https://a.example/")
    assert text == "Readable [link](https://a.example/x)"


def test_a_page_is_read_with_one_request(site, monkeypatch):
    methods = []
    real = browser._request_allowlisted
    monkeypatch.setattr(
        browser,
        "_request_allowlisted",
        lambda method, *a, **k: methods.append(method) or real(method, *a, **k),
    )
    browser.read_url(site + "/page")
    assert methods == ["GET"]


def test_error_status_is_named(site):
    assert browser.read_url(site + "/missing") == "HTTP 404 Not Found\n\nno such page"


def test_large_page_is_cut(site, monkeypatch):
    monkeypatch.setattr(plain, "MAX_BYTES", 1000)

    text = browser.read_url(site + "/large")

    assert text.count("a") < 1100
    assert "[The page was cut off after" in text


def test_page_that_never_ends_stops_at_the_deadline(site, monkeypatch):
    monkeypatch.setattr(plain, "MAX_SECONDS", 1)
    start = time.monotonic()

    text = browser.read_url(site + "/endless")

    assert time.monotonic() - start < 5
    assert "tick" in text
    assert "cut off after 1 seconds" in text


def test_redirect_is_followed_and_named(site):
    text = browser.read_url(site + "/redirect")

    assert "Redirected to http://127.0.0.1:" in text
    assert '{"version": "1.2"}' in text


@pytest.fixture
def get_only(monkeypatch):
    """Skip the HEAD check for PDFs, so that the reader's own request is tested."""
    monkeypatch.setattr(browser, "_is_pdf_url", lambda url: False)


def test_redirect_to_a_host_that_is_not_allowed_is_not_followed(site, get_only):
    set_session_allow_hosts(["localhost"])
    try:
        with pytest.raises(ValueError, match="allowed-hosts"):
            browser.read_url(site + "/redirect")
    finally:
        set_session_allow_hosts(None)


def test_the_requested_url_itself_is_checked(site, get_only):
    set_session_allow_hosts(["example.com"])
    try:
        with pytest.raises(ValueError, match="allowed-hosts"):
            browser.read_url(site + "/json")
    finally:
        set_session_allow_hosts(None)


def test_local_start_does_not_open_the_network_to_a_later_public_hop(
    site, monkeypatch, get_only
):
    # localhost (inside) redirects to 127.0.0.1 playing a public host, which
    # redirects back inside. The second hop comes from outside and is refused.
    monkeypatch.setattr(
        plain, "_addresses_are_public", lambda url: ["127.0.0.1" in url]
    )

    with pytest.raises(ValueError, match="inside the local network"):
        browser.read_url(site + "/bounce")


def test_blank_lines_go_but_code_keeps_them():
    html = "<p>use <code>```</code> fences</p><pre>a\n\n\n\nb ```</pre><p>c</p>"

    text = plain._html_to_text(html, "https://example.com/")

    assert "a\n\n\n\nb" in text


def test_public_page_cannot_redirect_into_the_local_network(
    site, monkeypatch, get_only
):
    # The test server stands in for both sides: "localhost" plays the public host.
    monkeypatch.setattr(
        plain, "_addresses_are_public", lambda url: ["127.0.0.1" not in url]
    )

    with pytest.raises(ValueError, match="inside the local network"):
        browser.read_url(site + "/redirect")


@pytest.mark.parametrize(
    ("url", "public"),
    [
        ("http://127.0.0.1/", False),
        ("http://[::1]:8000/", False),
        ("http://[::ffff:127.0.0.1]/", False),
        ("http://10.0.0.8/", False),
        ("http://169.254.169.254/latest/meta-data", False),
        ("http://93.184.215.14/", True),
    ],
)
def test_public_addresses(url, public):
    assert set(plain._addresses_are_public(url)) == {public}


@pytest.mark.parametrize(
    ("start", "followed"),
    [([True], False), ([True, False], False), ([False], True), ([], False)],
)
def test_only_a_wholly_local_start_may_redirect_inside(monkeypatch, start, followed):
    addresses = {"http://start/": start, "http://inside/": [False]}
    monkeypatch.setattr(plain, "_addresses_are_public", addresses.__getitem__)

    if followed:
        plain.refuse_redirect_into_local_network("http://start/", "http://inside/")
    else:
        with pytest.raises(ValueError, match="inside the local network"):
            plain.refuse_redirect_into_local_network("http://start/", "http://inside/")


def test_max_pages_reaches_a_pdf_the_head_check_missed(site, monkeypatch):
    seen = []
    monkeypatch.setattr(browser, "_is_pdf_url", lambda url: False)
    monkeypatch.setattr(
        browser,
        "_read_pdf_url",
        lambda url, max_pages=None, response=None: seen.append(
            (max_pages, response.content)
        ),
    )

    browser.read_url(site + "/pdf", max_pages=0)

    assert seen == [(0, b"%PDF-1.4")]


@pytest.mark.parametrize("head_check", [True, False])
def test_a_pdf_has_size_and_time_limits(site, monkeypatch, head_check):
    # Both ways in: the URL or HEAD says PDF, or only the GET's response does.
    if not head_check:
        monkeypatch.setattr(browser, "_is_pdf_url", lambda url: False)
    monkeypatch.setattr(browser, "has_pypdf", True)
    monkeypatch.setattr(plain, "MAX_PDF_BYTES", 4)
    assert browser.read_url(site + "/pdf").startswith(
        "Error reading PDF: it stopped after 0 MB"
    )
    monkeypatch.setattr(plain, "MAX_PDF_BYTES", 50 * 2**20)
    monkeypatch.setattr(plain, "MAX_PDF_SECONDS", 1)
    started = time.monotonic()
    result = browser.read_url(site + "/endless-pdf")
    assert result == "Error reading PDF: it stopped after 1 seconds"
    assert time.monotonic() - started < 10


def test_a_pdf_that_is_cut_short_closes_its_connection(site, monkeypatch):
    monkeypatch.setattr(browser, "has_pypdf", True)
    monkeypatch.setattr(plain, "MAX_PDF_BYTES", 4)
    closed = []
    close = requests.Response.close

    def record_close(self) -> None:
        closed.append(self.url)
        close(self)

    monkeypatch.setattr(requests.Response, "close", record_close)
    assert "it stopped" in browser._read_pdf_url(site + "/endless-pdf")
    assert closed == [site + "/endless-pdf"]


def test_tool_is_there_without_a_backend_and_offers_only_what_works():
    spec = browser.init()

    assert browser.has_browser_tool()
    assert [f.name for f in spec.functions or []] == [
        "read_url",
        "search",
        "pdf_to_images",
    ]
    shown = spec.instructions_format["tool"] + spec.get_examples("markdown")
    assert "read_url" in shown
    assert "screenshot_url" not in shown and "open_page" not in shown


def test_version_and_date_from_metadata_and_no_xml_noise():
    html = """<html><head><script type="application/ld+json">
    {"@graph": [{"@type": "SoftwareApplication", "softwareVersion": "v0.14.5",
    "dateModified": "2026-12-21"}]}
    </script><script type="application/ld+json">not json</script></head>
    <body><?xml version="1.0" ?><p>A time tracker.</p></body></html>"""

    text = plain._html_to_text(html, "https://example.com/")

    assert "softwareVersion: v0.14.5" in text
    assert "dateModified: 2026-12-21" in text
    assert "xml version" not in text
    assert "A time tracker." in text


def test_redirects_count_against_the_time_limit(site, monkeypatch, get_only):
    monkeypatch.setattr(plain, "MAX_SECONDS", -1)

    with pytest.raises(RuntimeError, match="took too long"):
        browser.read_url(site + "/redirect")


def test_blank_lines_collapse_outside_code_in_one_pass():
    text = "a\n\n\n\nb\n````\n```\n\n\n\nx\n````\n\n \n\nuse ``` here\n\n\nc"
    assert plain._collapse_blank_lines(text) == (
        "a\n\nb\n````\n```\n\n\n\nx\n````\n\nuse ``` here\n\nc"
    )
    # Fences that are never closed must not be searched for to the end each time.
    unclosed = "```x text\n" * 100_000
    started = time.monotonic()
    plain._collapse_blank_lines(unclosed)
    assert time.monotonic() - started < 5
