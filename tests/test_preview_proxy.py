"""Tests for the preview port proxy (gptme-cloud#910, Option A).

Covers:
- SSRF guard: privileged ports (<1024) and blocked ports (5700, 5900) are rejected.
- HTTP streaming proxy: successful and unreachable-target paths.
- WebSocket detection helper.
- ``_check_port`` boundary conditions.
"""

import contextlib
import socket
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

# Skip entire module when Flask is not installed.
pytest.importorskip("flask", reason="flask not installed; install -E server")

from flask.testing import FlaskClient  # fmt: skip

from gptme.server.preview_proxy_api import (  # fmt: skip
    _BLOCKED_PORTS,
    _MIN_ALLOWED_PORT,
    PREVIEW_CSP_SANDBOX,
    _build_upstream_request_line,
    _check_port,
    _forward_request_headers,
    _forward_response_headers,
    _is_websocket_upgrade,
    _sanitize_query_string,
    _websocket_tunnel,
)
from gptme.server.preview_tickets import PreviewTickets  # fmt: skip

pytestmark = [pytest.mark.timeout(10)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@contextmanager
def _loopback_http_server(response_body: bytes = b"hello", status: int = 200):
    """Spin up a minimal HTTP server on a random loopback port.

    Yields the port number.  The server shuts down when the context exits.
    """

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)

        def log_message(self, *args):  # silence test output
            pass

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield port
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# Unit tests for _check_port
# ---------------------------------------------------------------------------


class TestCheckPort:
    def test_accepts_valid_high_port(self):
        assert _check_port(8080) is None

    def test_accepts_minimum_allowed_port(self):
        assert _check_port(_MIN_ALLOWED_PORT) is None

    def test_rejects_port_zero(self):
        assert _check_port(0) is not None

    def test_rejects_privileged_port_80(self):
        assert _check_port(80) is not None

    def test_rejects_privileged_port_1023(self):
        assert _check_port(1023) is not None

    def test_rejects_port_above_65535(self):
        assert _check_port(65536) is not None

    @pytest.mark.parametrize("port", sorted(_BLOCKED_PORTS))
    def test_rejects_explicitly_blocked_port(self, port: int):
        err = _check_port(port)
        assert err is not None, f"port {port} should be blocked"

    def test_accepts_novnc_websockify_port(self):
        """Port 6080 (noVNC / websockify) must be allowed."""
        assert _check_port(6080) is None

    def test_accepts_vite_default_port(self):
        """Port 5173 (Vite dev server default) must be allowed."""
        assert _check_port(5173) is None


# ---------------------------------------------------------------------------
# Unit tests for _is_websocket_upgrade
# ---------------------------------------------------------------------------


class TestIsWebsocketUpgrade:
    def test_detects_upgrade_request(self, client: FlaskClient):
        """_is_websocket_upgrade returns True for an Upgrade: websocket header."""
        with client.application.test_request_context(
            "/preview/6080/",
            headers={
                "Upgrade": "websocket",
                "Connection": "Upgrade",
            },
        ):
            import flask

            assert _is_websocket_upgrade(flask.request) is True

    def test_ignores_plain_request(self, client: FlaskClient):
        with client.application.test_request_context("/preview/6080/"):
            import flask

            assert _is_websocket_upgrade(flask.request) is False

    def test_case_insensitive(self, client: FlaskClient):
        with client.application.test_request_context(
            "/preview/6080/",
            headers={
                "Upgrade": "WebSocket",
                "Connection": "upgrade",
            },
        ):
            import flask

            assert _is_websocket_upgrade(flask.request) is True


# ---------------------------------------------------------------------------
# Integration tests via Flask test client
# ---------------------------------------------------------------------------


class TestPreviewProxySSRF:
    """Proxy returns 400 for disallowed ports (SSRF guard)."""

    def test_blocks_port_80(self, client: FlaskClient):
        resp = client.get("/preview/80/index.html")
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data

    def test_blocks_port_1023(self, client: FlaskClient):
        resp = client.get("/preview/1023/")
        assert resp.status_code == 400

    def test_blocks_gptme_server_port(self, client: FlaskClient):
        """Port 5700 (gptme-server) is explicitly blocked to prevent loops."""
        resp = client.get("/preview/5700/")
        assert resp.status_code == 400

    def test_blocks_raw_vnc_port(self, client: FlaskClient):
        """Port 5900 (x11vnc) is blocked; only websockify/noVNC on 6080 is allowed."""
        resp = client.get("/preview/5900/")
        assert resp.status_code == 400


class TestPreviewProxyHTTP:
    """HTTP forwarding through the proxy."""

    def test_proxy_successful_get(self, client: FlaskClient):
        """The proxy forwards a GET to a real local server and streams back the body."""
        with _loopback_http_server(b"world") as port:
            resp = client.get(f"/preview/{port}/")
            assert resp.status_code == 200
            assert resp.data == b"world"

    def test_proxy_unreachable_target_returns_502(self, client: FlaskClient):
        """A connection refused to a closed port produces a 502."""
        # Pick a port that is very likely to be closed (OS will refuse immediately).
        # Bind + immediately close to get a port we know is free/closed.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        # s is now closed; the port is not listening.
        resp = client.get(f"/preview/{closed_port}/")
        assert resp.status_code == 502

    @staticmethod
    def _closed_port() -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def test_unreachable_target_browser_gets_retrying_html_page(
        self, client: FlaskClient
    ):
        """A browser navigation gets a readable, self-retrying page, not JSON."""
        port = self._closed_port()
        resp = client.get(
            f"/preview/{port}/",
            headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"},
        )
        assert resp.status_code == 502
        assert resp.mimetype == "text/html"
        body = resp.get_data(as_text=True)
        assert f"Preview unavailable on port {port}" in body
        assert "may not be running" in body
        assert "location.reload()" in body
        assert resp.headers["Cache-Control"] == "private, no-store"
        assert "default-src 'none'" in resp.headers["Content-Security-Policy"]
        # Exception details (which could leak internals) are not rendered.
        assert "Errno" not in body

    @pytest.mark.slow
    def test_listening_target_disconnect_does_not_claim_nothing_listens(
        self, client: FlaskClient
    ):
        """A listening HTTP service can close the socket without a response."""

        class _DisconnectHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.close_connection = True

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _DisconnectHandler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            resp = client.get(f"/preview/{port}/", headers={"Accept": "text/html"})
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=3)
        assert resp.status_code == 502
        assert resp.mimetype == "text/html"
        body = resp.get_data(as_text=True)
        assert f"Preview unavailable on port {port}" in body
        assert "not responding correctly" in body
        assert "Nothing is listening" not in body
        assert "no app is accepting connections" not in body

    @pytest.mark.parametrize("accept", [None, "*/*", "application/json"])
    def test_unreachable_target_api_clients_keep_json(
        self, client: FlaskClient, accept: str | None
    ):
        port = self._closed_port()
        headers = {"Accept": accept} if accept else {}
        resp = client.get(f"/preview/{port}/", headers=headers)
        assert resp.status_code == 502
        assert resp.is_json
        assert resp.get_json()["error"].startswith("target unreachable")

    def test_unreachable_target_non_get_keeps_json(self, client: FlaskClient):
        """A self-reloading page must not replace the response to a POST."""
        port = self._closed_port()
        resp = client.post(f"/preview/{port}/", headers={"Accept": "text/html"})
        assert resp.status_code == 502
        assert resp.is_json

    def test_proxy_forwards_path_and_query(self, client: FlaskClient):
        """The subpath and query-string are forwarded to the upstream server."""
        received: list[str] = []

        class _CaptureHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        client.get(f"/preview/{port}/some/path?foo=bar")
        t.join(timeout=3)

        assert received == ["/some/path?foo=bar"]
        srv.server_close()

    def test_api_v2_preview_is_not_mounted(self, client: FlaskClient):
        """Untrusted preview content must not live under the /api/ cookie path."""
        resp = client.get("/api/v2/preview/6080/")
        assert resp.status_code == 404

    def test_does_not_forward_authorization_or_cookie(self, client: FlaskClient):
        """Bearer tokens and auth cookies must not leak to loopback listeners."""
        captured: list[dict[str, str]] = []

        class _CaptureHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                captured.append({k.lower(): v for k, v in self.headers.items()})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        client.get(
            f"/preview/{port}/",
            headers={
                "Authorization": "Bearer super-secret-token",
                "Cookie": "gptme_token=super-secret-token",
                "X-Forwarded-User": "erik",
                "X-Auth-Request-Access-Token": "traefik-token",
                "X-Supabase-User-Id": "user-id",
                "X-Supabase-User-Token": "user-jwt",
                "X-User-LLM-API-Key": "user-api-key",
                "X-Remote-User": "erik",
                "X-Remote-Email": "erik@example.com",
                "X-Api-Key": "api-key",
                "X-Custom-App-Header": "keep-me",
            },
        )
        t.join(timeout=3)
        srv.server_close()

        assert captured, "upstream should have received the proxied request"
        headers = captured[0]
        assert "authorization" not in headers
        assert "cookie" not in headers
        assert "x-forwarded-user" not in headers
        assert "x-auth-request-access-token" not in headers
        assert "x-supabase-user-id" not in headers
        assert "x-supabase-user-token" not in headers
        assert "x-user-llm-api-key" not in headers
        assert "x-remote-user" not in headers
        assert "x-remote-email" not in headers
        # Generic app-facing credentials are intentionally forwarded.
        assert headers.get("x-api-key") == "api-key"
        assert headers.get("x-custom-app-header") == "keep-me"

    def test_strips_token_query_param(self, client: FlaskClient):
        """Deprecated ?token= auth must not be forwarded upstream."""
        received: list[str] = []

        class _CaptureHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        client.get(f"/preview/{port}/page?token=secret&foo=bar")
        t.join(timeout=3)
        srv.server_close()

        assert received == ["/page?foo=bar"]

    def test_decoded_gzip_does_not_keep_content_encoding(self, client: FlaskClient):
        """Decoded gzip bodies must not keep Content-Encoding: gzip."""
        import gzip

        raw = b"hello gzip body"
        compressed = gzip.compress(raw)

        class _GzipHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(compressed)))
                self.end_headers()
                self.wfile.write(compressed)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _GzipHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        resp = client.get(
            f"/preview/{port}/",
            headers={"Accept-Encoding": "gzip"},
        )
        t.join(timeout=3)
        srv.server_close()

        assert resp.status_code == 200
        assert resp.data == raw
        assert "Content-Encoding" not in resp.headers
        assert resp.headers.get("Content-Encoding") is None

    def test_html_response_is_unique_origin_sandboxed(self, client: FlaskClient):
        """HTML previews must not inherit gptme-server origin privileges."""
        html = (
            b"<html><body><script>fetch('/api/v2/conversations')</script></body></html>"
        )

        class _HtmlHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header(
                    "Content-Security-Policy",
                    "sandbox allow-scripts allow-same-origin",
                )
                self.end_headers()
                self.wfile.write(html)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _HtmlHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        resp = client.get(f"/preview/{port}/index.html")
        t.join(timeout=3)
        srv.server_close()

        assert resp.status_code == 200
        csp = resp.headers.get("Content-Security-Policy", "")
        assert csp == PREVIEW_CSP_SANDBOX
        assert "allow-same-origin" not in csp
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"

    def test_plain_text_does_not_get_csp_sandbox(self, client: FlaskClient):
        """Non-document responses only get nosniff, not a document sandbox."""
        with _loopback_http_server(b"hello") as port:
            resp = client.get(f"/preview/{port}/")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert "Content-Security-Policy" not in resp.headers

    @pytest.mark.parametrize(
        "content_type",
        [
            None,  # Flask would serve the body as text/html
            "",
            "application/rss+xml",
            "application/atom+xml; charset=utf-8",
            "application/mathml+xml",
            "text/xsl",
            "text/plain, application/xhtml+xml",  # browsers use the last valid type
            "text/plain,text/html",
            ["text/plain", "text/html"],  # repeated header, joined by requests
            "not a media type",
            "multipart/x-mixed-replace; boundary=B",  # Firefox, Safari render text/html parts
        ],
    )
    def test_script_capable_or_untyped_response_is_sandboxed(
        self, client: FlaskClient, content_type: str | list[str] | None
    ):
        """XML documents browsers render, and untyped bodies, must be sandboxed too."""
        body = (
            b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
            b"<script>fetch('/api/v2/conversations')</script></html>"
        )

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                values = (
                    [content_type] if isinstance(content_type, str) else content_type
                )
                for value in values or []:
                    self.send_header("Content-Type", value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        resp = client.get(f"/preview/{port}/feed")
        t.join(timeout=3)
        srv.server_close()

        assert resp.status_code == 200
        assert resp.headers.get("Content-Security-Policy") == PREVIEW_CSP_SANDBOX

    def test_strips_upstream_set_cookie(self, client: FlaskClient):
        """Untrusted upstreams must not overwrite the preview auth cookie."""

        class _CookieHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header(
                    "Set-Cookie",
                    "gptme_auth=poisoned; Path=/preview/",
                )
                self.send_header("Clear-Site-Data", '"cookies"')
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _CookieHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        resp = client.get(f"/preview/{port}/")
        t.join(timeout=3)
        srv.server_close()

        assert resp.status_code == 200
        assert resp.data == b"ok"
        assert resp.headers.get("Set-Cookie") is None
        assert resp.headers.getlist("Set-Cookie") == []
        assert resp.headers.get("Clear-Site-Data") is None
        assert client.get_cookie("gptme_auth") is None

    def test_responses_are_never_cacheable(self, client: FlaskClient):
        """Upstream cache policy is replaced so an authenticated preview is not stored."""

        class _CacheHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Cache-Control", "public, max-age=31536000")
                self.send_header("Expires", "Wed, 01 Jan 2031 00:00:00 GMT")
                self.send_header("Pragma", "cache")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), _CacheHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()

        resp = client.get(f"/preview/{port}/")
        t.join(timeout=3)
        srv.server_close()

        assert resp.status_code == 200
        assert resp.headers.getlist("Cache-Control") == ["private, no-store"]
        assert resp.headers.get("Expires") is None
        assert resp.headers.get("Pragma") is None

    def test_default_response_is_not_cacheable(self, client: FlaskClient):
        with _loopback_http_server(b"hello") as port:
            resp = client.get(f"/preview/{port}/")
        assert resp.headers.get("Cache-Control") == "private, no-store"


class TestUpstreamRequestLineValidation:
    """Raw WebSocket upgrade bytes must not carry control chars or spaces."""

    @staticmethod
    def _build(client: FlaskClient, subpath: str, **kwargs) -> bytes:
        import flask

        with client.application.test_request_context(
            "/preview/6080/ws",
            headers={"Upgrade": "websocket", "Connection": "Upgrade"},
        ):
            return _build_upstream_request_line(
                6080, subpath, dict(flask.request.environ), **kwargs
            )

    def test_clean_path_is_built(self, client: FlaskClient):
        raw = self._build(client, "ws/stream", query="a=1")
        assert raw.startswith(b"GET /ws/stream?a=1 HTTP/1.1\r\n")
        assert b"Host: 127.0.0.1:6080\r\n" in raw

    @pytest.mark.parametrize(
        "subpath",
        ["a\rX-Injected: 1", "a b", "a\x00b", "ws HTTP/1.1\r\nX-Injected: 1", "a\x7fb"],
    )
    def test_unsafe_subpath_rejected(self, client: FlaskClient, subpath: str):
        with pytest.raises(ValueError, match="invalid character"):
            self._build(client, subpath)

    def test_unsafe_query_rejected(self, client: FlaskClient):
        with pytest.raises(ValueError, match="invalid character"):
            self._build(client, "ws", query="a=1 HTTP/1.1\r\nX-Injected: 1")

    @pytest.mark.parametrize("value", ["v\r\nX-Injected: 1", "v\x00", "v\nX: 1"])
    def test_unsafe_extra_header_rejected(self, client: FlaskClient, value: str):
        with pytest.raises(ValueError, match="invalid character"):
            self._build(client, "ws", extra_headers={"X-Secret": value})

    def test_tunnel_returns_400_before_connecting(
        self, client: FlaskClient, monkeypatch: pytest.MonkeyPatch
    ):
        import flask

        import gptme.server.preview_proxy_api as mod

        def _no_connect(*args, **kwargs):
            raise AssertionError("must not open a socket for an invalid request")

        monkeypatch.setattr(mod.socket, "create_connection", _no_connect)
        monkeypatch.setattr(mod, "_get_raw_client_socket", lambda environ: object())
        with client.application.test_request_context(
            "/preview/6080/ws",
            headers={"Upgrade": "websocket", "Connection": "Upgrade"},
        ):
            resp = _websocket_tunnel(6080, "a\rX: 1", dict(flask.request.environ))
        assert resp.status_code == 400


class TestHeaderHelpers:
    def test_sanitize_drops_token(self):
        assert _sanitize_query_string("token=secret&foo=bar") == "foo=bar"
        assert _sanitize_query_string("token=secret") == ""
        assert _sanitize_query_string("") == ""

    def test_sanitize_drops_the_ticket_that_the_page_connects_with(self):
        ticket = PreviewTickets().issue(6080)
        query = f"path=preview%2F6080%2F~ticket%2F{ticket}%2Fwebsockify&autoconnect=1"
        forwarded = _sanitize_query_string(query)
        assert ticket not in forwarded
        assert forwarded.endswith("&autoconnect=1")

    @pytest.mark.parametrize(
        "name",
        [
            "X-authentik-jwt",
            "X-Amzn-Oidc-Accesstoken",
            "X-MS-TOKEN-AAD-ACCESS-TOKEN",
            "X-MS-CLIENT-PRINCIPAL-NAME",
            "X-Goog-Authenticated-User-Email",
            "X-Vouch-IdP-AccessToken",
            "Teleport-Jwt-Assertion",
            "Tailscale-User-Login",
            "X-WebAuth-User",
        ],
    )
    def test_identity_proxy_headers_do_not_reach_the_preview(self, name: str):
        assert _forward_request_headers([(name, "value")]) == {}

    def test_forward_request_headers_strips_identity(self):
        headers = [
            ("Authorization", "Bearer abc"),
            ("Cookie", "gptme_token=abc"),
            ("X-Forwarded-User", "bob"),
            ("X-Auth-Request-Email", "a@b.c"),
            ("X-Supabase-User-Token", "jwt"),
            ("x-user-llm-api-key", "key"),
            ("X-Remote-User", "bob"),
            ("X-Remote-Email", "bob@example.com"),
            ("Remote-User", "bob"),
            ("Remote-Email", "bob@example.com"),
            ("Remote-Groups", "admins"),
            ("Remote-Name", "Bob"),
            ("Cf-Access-Jwt-Assertion", "jwt"),
            ("X-Goog-Iap-Jwt-Assertion", "jwt"),
            ("X-Pomerium-Jwt-Assertion", "jwt"),
            ("X-Api-Key", "app-key"),
            ("Accept", "text/html"),
            ("Host", "example.com"),
            ("Connection", "keep-alive"),
            ("Accept-Encoding", "gzip"),
        ]
        forwarded = _forward_request_headers(headers, drop_accept_encoding=True)
        lower = {k.lower() for k in forwarded}
        assert "authorization" not in lower
        assert "cookie" not in lower
        assert "x-forwarded-user" not in lower
        assert "x-auth-request-email" not in lower
        assert "x-supabase-user-token" not in lower
        assert "x-user-llm-api-key" not in lower
        assert "x-remote-user" not in lower
        assert "x-remote-email" not in lower
        assert (
            not {
                "remote-user",
                "remote-email",
                "remote-groups",
                "remote-name",
                "cf-access-jwt-assertion",
                "x-goog-iap-jwt-assertion",
                "x-pomerium-jwt-assertion",
            }
            & lower
        )
        assert "host" not in lower
        assert "connection" not in lower
        # Generic app-facing credentials are intentionally forwarded.
        assert forwarded["X-Api-Key"] == "app-key"
        assert forwarded.get("Accept-Encoding") == "identity"
        assert forwarded["Accept"] == "text/html"

    def test_forward_response_headers_strips_cookies(self):
        headers = {
            "Content-Type": "text/html",
            "Set-Cookie": "gptme_auth=poisoned; Path=/preview/",
            "Set-Cookie2": "obsolete=1",
            "Clear-Site-Data": '"cookies"',
            "Content-Encoding": "gzip",
            "Content-Security-Policy": "sandbox allow-same-origin",
            "Connection": "close",
            "Cache-Control": "public, max-age=60",
            "Expires": "Wed, 01 Jan 2031 00:00:00 GMT",
            "Pragma": "cache",
            "Service-Worker-Allowed": "/",
            "NEL": '{"report_to": "x", "max_age": 9999, "success_fraction": 1}',
            "Report-To": '{"group": "x", "max_age": 9999, "endpoints": []}',
            "Strict-Transport-Security": "max-age=9999; includeSubDomains",
            "Alt-Svc": 'h2=":9999"',
            "X-Custom": "keep",
        }
        forwarded = _forward_response_headers(headers)
        lower = {key.lower() for key, _ in forwarded}
        assert "set-cookie" not in lower
        assert "set-cookie2" not in lower
        assert "clear-site-data" not in lower
        assert "content-encoding" not in lower
        assert "content-security-policy" not in lower
        assert "connection" not in lower
        assert not {"cache-control", "expires", "pragma"} & lower
        assert "service-worker-allowed" not in lower
        # Headers a browser applies to the whole origin.
        assert (
            not {
                "nel",
                "report-to",
                "strict-transport-security",
                "alt-svc",
            }
            & lower
        )
        assert ("X-Custom", "keep") in forwarded
        assert ("Content-Type", "text/html") in forwarded


# ---------------------------------------------------------------------------
# WebSocket handshakes through a real Werkzeug server
# ---------------------------------------------------------------------------


_WS_TOKEN = "preview-ws-token"


@contextmanager
def _upgrade_echo_server(response: bytes | None = None):
    """Accept connections, answer with *response* (a plain 101), then echo bytes.

    Yields ``(port, requests)`` where *requests* collects the raw handshakes.
    """
    listener = socket.create_server(("127.0.0.1", 0))
    requests: list[bytes] = []

    def _serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(5)
                head = b""
                while b"\r\n\r\n" not in head:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    head += chunk
                requests.append(head)
                conn.sendall(
                    response
                    or b"HTTP/1.1 101 Switching Protocols\r\n"
                    b"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
                )
                if data := conn.recv(4096):
                    conn.sendall(b"echo:" + data)

    threading.Thread(target=_serve, daemon=True).start()
    try:
        yield listener.getsockname()[1], requests
    finally:
        listener.close()


@pytest.fixture(params=["auth", "no-auth"])
def preview_ws(request, monkeypatch):
    """Handshake with a served app; returns ``(status, echoed, upstream_requests)``."""
    from werkzeug.serving import make_server

    from gptme.server import auth
    from gptme.server.app import create_app

    monkeypatch.setattr(auth, "_server_token", _WS_TOKEN)
    monkeypatch.setattr(auth, "_auth_enabled", True)
    if request.param == "no-auth":
        monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")
    else:
        monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    app = create_app(cors_origin="http://trusted.example")
    monkeypatch.setattr(auth, "_auth_enabled", request.param == "auth")

    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def _connect(origin: str | None, *, path: str = "hmr", bearer: bool = False):
        own = f"http://127.0.0.1:{server.server_port}"
        with _upgrade_echo_server() as (port, requests):
            lines = [
                f"GET /preview/{port}/{path} HTTP/1.1",
                f"Host: 127.0.0.1:{server.server_port}",
                "Connection: keep-alive, Upgrade",
                "Upgrade: websocket",
                "Sec-WebSocket-Version: 13",
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
                f"Authorization: Bearer {_WS_TOKEN}"
                if bearer
                else f"Cookie: gptme_auth={_WS_TOKEN}",
            ]
            if origin is not None:
                lines.append(f"Origin: {own if origin == 'own' else origin}")
            with socket.create_connection(
                ("127.0.0.1", server.server_port), timeout=5
            ) as sock:
                sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
                head = b""
                while b"\r\n\r\n" not in head:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    head += chunk
                status = int(head.split(b" ", 2)[1])
                echoed = b""
                if status == 101:
                    sock.sendall(b"ping")
                    echoed = sock.recv(4096)
            return status, echoed, list(requests)

    try:
        yield _connect
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("path", ["", "hmr"])
@pytest.mark.parametrize("origin", ["own", "http://trusted.example", None])
def test_websocket_from_allowed_origin_reaches_the_target(preview_ws, origin, path):
    status, echoed, requests = preview_ws(origin, path=path)

    assert (status, echoed) == (101, b"echo:ping")
    assert requests[0].startswith(f"GET /{path} HTTP/1.1".encode())
    assert _WS_TOKEN.encode() not in requests[0]


@pytest.mark.parametrize(
    "origin", ["http://127.0.0.1:8888", "https://evil.example", "null", ""]
)
def test_websocket_from_other_origin_is_rejected(preview_ws, origin):
    status, _, requests = preview_ws(origin)

    assert status == 403
    assert requests == []


def test_websocket_with_bearer_header_skips_the_origin_check(preview_ws):
    status, echoed, _ = preview_ws("https://client.example", bearer=True)

    assert (status, echoed) == (101, b"echo:ping")


def _read_handshake(raw: bytes, *, chunk: int = 7) -> bytes | None:
    """Feed *raw* to the handshake reader in small pieces, then close."""
    from gptme.server.preview_proxy_api import _read_handshake_response

    ours, theirs = socket.socketpair()

    def feed() -> None:
        # In a thread: a large input would fill the socket buffer before we read.
        # The reader may hang up early, which ends the feed.
        with contextlib.suppress(OSError):
            for i in range(0, len(raw), chunk):
                theirs.sendall(raw[i : i + chunk])
            theirs.shutdown(socket.SHUT_WR)

    with ours, theirs:
        threading.Thread(target=feed, daemon=True).start()
        result = _read_handshake_response(ours)
        rest = b""
        while result is not None and (data := ours.recv(4096)):
            rest += data
        return None if result is None else result + rest


@pytest.mark.parametrize("eol", [b"\r\n", b"\n"])
@pytest.mark.parametrize(
    "header",
    [
        b"Set-Cookie: gptme_auth=x; Path=/preview/",
        b"SET-COOKIE : gptme_auth=x",
        b"Set-Cookie: a=b;<eol> Path=/preview/",
        b"Clear-Site-Data: *",
        b"Content-Security-Policy: sandbox",
    ],
)
def test_handshake_response_drops_origin_wide_headers(header, eol):
    frame = b"\x81\x04Set-"
    raw = eol.join(
        [b"HTTP/1.1 101 OK", b"Upgrade: websocket", header, b"X-App: 1", b"", b""]
    ).replace(b"<eol>", eol)

    assert _read_handshake(raw + frame) == (
        b"HTTP/1.1 101 OK\r\nUpgrade: websocket\r\nX-App: 1\r\n\r\n" + frame
    )


@pytest.mark.parametrize(
    "raw",
    [
        b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 101 OK\r\nSet-Cookie: a=b\r\n\r\n",
        b"HTTP/1.1 200 OK\r\nSet-Cookie: a=b\r\n\r\n",
        b"HTTP/1.1 101 OK\r\nUpgrade: websocket\r\n",
        b"not http\r\n\r\n",
        b"",
    ],
)
def test_other_handshake_responses_are_refused(raw):
    assert _read_handshake(raw) is None


def test_endless_handshake_response_is_refused():
    assert (
        _read_handshake(b"HTTP/1.1 101 OK\r\nX: " + b"a" * 100_000, chunk=4096) is None
    )


def test_refused_websocket_gets_a_502(preview_ws, monkeypatch):
    refusal = b"HTTP/1.1 403 Forbidden\r\nSet-Cookie: a=b\r\nContent-Length: 0\r\n\r\n"
    original = _upgrade_echo_server
    monkeypatch.setitem(globals(), "_upgrade_echo_server", lambda: original(refusal))

    status, _, requests = preview_ws("own")

    assert status == 502
    assert len(requests) == 1


# ---------------------------------------------------------------------------
# Tickets: a sandboxed page has no cookie and sends "Origin: null"
# ---------------------------------------------------------------------------


@pytest.fixture
def tickets(monkeypatch):
    """An empty ticket store and a clock that the test moves."""
    import time
    from types import SimpleNamespace

    from gptme.server import preview_proxy_api, preview_tickets

    store = preview_tickets.PreviewTickets()
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(preview_proxy_api, "preview_tickets", store)
    monkeypatch.setattr(
        preview_tickets,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, time=time.time),
    )
    store.clock = clock  # type: ignore[attr-defined]
    return store


@pytest.fixture
def ticket_app(monkeypatch, tickets):
    """Serve an app with auth on; returns its test client and its port."""
    from werkzeug.serving import make_server

    from gptme.server import auth
    from gptme.server.app import create_app

    monkeypatch.setattr(auth, "_server_token", _WS_TOKEN)
    monkeypatch.setattr(auth, "_auth_enabled", True)
    monkeypatch.delenv("GPTME_DISABLE_AUTH", raising=False)
    app = create_app()
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield app.test_client(), server.server_port
    finally:
        server.shutdown()
        server.server_close()


def _sandboxed_handshake(server_port: int, path: str) -> tuple[int, bytes]:
    """What a sandboxed page sends: no cookie, no token, a null origin."""
    lines = [
        f"GET {path} HTTP/1.1",
        f"Host: 127.0.0.1:{server_port}",
        "Connection: Upgrade",
        "Upgrade: websocket",
        "Sec-WebSocket-Version: 13",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "Origin: null",
    ]
    with socket.create_connection(("127.0.0.1", server_port), timeout=5) as sock:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head and (chunk := sock.recv(4096)):
            head += chunk
        status = int(head.split(b" ", 2)[1])
        if status != 101:
            return status, b""
        sock.sendall(b"ping")
        return status, sock.recv(4096)


def _mint(client: FlaskClient, port: int) -> str:
    resp = client.post(
        f"/api/v2/preview/{port}/ticket",
        headers={"Authorization": f"Bearer {_WS_TOKEN}"},
    )
    assert resp.status_code == 200
    return resp.get_json()["path"]


def test_ticket_opens_a_websocket_for_a_sandboxed_page(ticket_app):
    client, server_port = ticket_app
    with _upgrade_echo_server() as (port, requests):
        path = _mint(client, port)
        for _ in range(2):  # the page reconnects with the ticket it has
            assert _sandboxed_handshake(server_port, f"{path}ws?a=1") == (
                101,
                b"echo:ping",
            )

    assert requests[0].startswith(b"GET /ws?a=1 HTTP/1.1\r\n")
    assert path.split("/")[-2].encode() not in b"".join(requests)


def test_foreign_page_without_a_valid_ticket_is_refused(ticket_app, tickets):
    client, server_port = ticket_app
    with _upgrade_echo_server() as (port, requests):
        ticket = tickets.issue(port + 1 if port < 65535 else port - 1)
        for path in (
            f"/preview/{port}/ws",
            f"/preview/{port}/~ticket/guess/ws",
            f"/preview/{port}/~ticket//ws",
            f"/preview/{port}/~ticket/{ticket}/ws",  # another port's ticket
        ):
            status, _ = _sandboxed_handshake(server_port, path)
            assert status in (308, 401), path
    assert requests == []


def test_ticket_loads_the_page_but_nothing_else(ticket_app):
    client, _ = ticket_app
    with _loopback_http_server(b"code") as port:
        path = _mint(client, port)
        resp = client.get(f"{path}app/ui.js", headers={"Origin": "null"})
        assert (resp.status_code, resp.data) == (200, b"code")
        # Module scripts of a page without an origin are CORS requests.
        assert resp.headers.getlist("Access-Control-Allow-Origin") == ["*"]
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert client.get(path).status_code == 200

        assert client.get(f"/preview/{port}/app/ui.js").status_code == 401

    ticket = path.split("/")[-2]
    for headers in ({"Authorization": f"Bearer {ticket}"}, {}):
        resp = client.get(f"/api/v2/conversations?token={ticket}", headers=headers)
        assert resp.status_code == 401


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_ticket_only_reads_even_with_a_login(ticket_app, monkeypatch, method):
    """Such a request must not reach the route that forwards the ticket to the app."""
    client, _ = ticket_app
    path = _mint(client, 6080)
    monkeypatch.setattr(
        "gptme.server.preview_proxy_api._http_stream_proxy",
        lambda *args: pytest.fail(f"forwarded {args}"),
    )
    for url in (path, f"{path}form"):
        resp = client.open(
            url, method=method, headers={"Authorization": f"Bearer {_WS_TOKEN}"}
        )
        assert resp.status_code == 405


def test_login_does_not_rescue_a_bad_ticket(ticket_app):
    """Answers under a ticket are readable by every origin, so no cookie may count."""
    client, _ = ticket_app
    with _loopback_http_server() as port:
        resp = client.get(
            f"/preview/{port}/~ticket/guess/",
            headers={"Authorization": f"Bearer {_WS_TOKEN}"},
        )
    assert resp.status_code == 401
    assert "Access-Control-Allow-Origin" not in resp.headers


def test_ticket_needs_a_login_and_an_allowed_port(ticket_app):
    client, _ = ticket_app
    assert client.post("/api/v2/preview/6080/ticket").status_code == 401
    auth = {"Authorization": f"Bearer {_WS_TOKEN}"}
    assert client.post("/api/v2/preview/5900/ticket", headers=auth).status_code == 400


def test_ticket_is_in_use_until_the_answer_was_sent(ticket_app, tickets):
    """A page can hold an event stream open for longer than a ticket may idle."""
    client, _ = ticket_app
    with _loopback_http_server(b"code") as port:
        path = _mint(client, port)
        entry = tickets._tickets[path.split("/")[-2]]
        resp = client.get(path, buffered=False)
        assert entry.in_use == 1
        assert resp.data == b"code"
        resp.close()
        assert entry.in_use == 0


def test_failed_request_does_not_log_the_ticket(ticket_app, monkeypatch, caplog):
    client, _ = ticket_app
    path = _mint(client, 6080)

    def _fail(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr("gptme.server.preview_proxy_api._http_stream_proxy", _fail)
    client.application.testing = False
    client.application.config["PROPAGATE_EXCEPTIONS"] = False
    assert client.get(f"{path}vnc.html").status_code == 500
    assert "~ticket/gptme-pvt-REDACTED/vnc.html" in caplog.text
    assert path.split("/")[-2] not in caplog.text


def test_ticket_ends_when_unused_or_old(tickets):
    from gptme.server.preview_tickets import TICKET_IDLE_SECONDS, TICKET_MAX_SECONDS

    def works(ticket: str) -> bool:
        with tickets.use(ticket, 6080) as valid:
            return valid

    idle = tickets.issue(6080)
    tickets.clock.now += TICKET_IDLE_SECONDS - 1
    assert works(idle)
    tickets.clock.now += TICKET_IDLE_SECONDS - 1
    assert works(idle)
    tickets.clock.now += TICKET_IDLE_SECONDS
    assert not works(idle)

    # A connection that stays open keeps the ticket for the next one, up to the limit.
    held = tickets.issue(6080)
    with tickets.use(held, 6080):
        tickets.clock.now += TICKET_IDLE_SECONDS * 2
        tickets.issue(6080)
        assert works(held)
        tickets.clock.now += TICKET_IDLE_SECONDS * 2
    assert works(held)
    with tickets.use(held, 6080):
        tickets.clock.now += TICKET_MAX_SECONDS
        assert not works(held)


def test_longest_unused_ticket_makes_room(tickets, monkeypatch):
    monkeypatch.setattr("gptme.server.preview_tickets.MAX_TICKETS", 3)

    def works(ticket: str) -> bool:
        with tickets.use(ticket, 6080) as valid:
            return valid

    held = tickets.issue(6080)
    with tickets.use(held, 6080):  # the oldest, but its page is connected
        used, unused = tickets.issue(6080), tickets.issue(6080)
        tickets.clock.now += 1
        assert works(used)
        tickets.clock.now += 1
        new = tickets.issue(6080)
        assert [works(t) for t in (held, used, unused, new)] == [
            True,
            True,
            False,
            True,
        ]
