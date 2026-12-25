"""Reading a page with nothing but what gptme installs."""

import gzip
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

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
        elif path == "/binary":
            self._send(b"\x00\x01", "application/zip")
        elif path == "/missing":
            self._send(b"no such page", "text/plain", 404)
        elif path == "/large":
            self._send(b"a" * 4000, "text/plain")
        elif path == "/redirect":
            # The same server under its address, which the client asked by name.
            target = f"http://127.0.0.1:{self.headers['Host'].split(':')[1]}/json"
            self._send(b"", "text/plain", 302, Location=target)
        elif path == "/endless":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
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


def test_redirect_to_a_host_that_is_not_allowed_is_not_followed(site):
    set_session_allow_hosts(["localhost"])
    try:
        with pytest.raises(ValueError, match="allowed-hosts"):
            browser.read_url(site + "/redirect")
    finally:
        set_session_allow_hosts(None)


def test_public_page_cannot_redirect_into_the_local_network(site, monkeypatch):
    # The test server stands in for both sides: "localhost" plays the public host.
    monkeypatch.setattr(plain, "_is_local_network", lambda url: "127.0.0.1" in url)

    with pytest.raises(ValueError, match="inside the local network"):
        browser.read_url(site + "/redirect")


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://127.0.0.1/", True),
        ("http://[::1]:8000/", True),
        ("http://10.0.0.8/", True),
        ("http://169.254.169.254/latest/meta-data", True),
        ("http://93.184.215.14/", False),
    ],
)
def test_local_network_addresses(url, local):
    assert plain._is_local_network(url) is local


def test_tool_is_there_without_a_backend_and_offers_only_what_works():
    spec = browser.init()

    assert browser.has_browser_tool()
    assert [f.name for f in spec.functions or []] == [
        "read_url",
        "search",
        "pdf_to_images",
    ]
    assert "screenshot_url" not in spec.instructions_format["tool"]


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
