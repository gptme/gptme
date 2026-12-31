"""
Preview port proxy for gptme-server.

Exposes in-pod TCP ports under the authenticated ``/preview/{port}/`` path
so that the browser (and noVNC) can reach agent-started services without
any infrastructure changes.

Preview content is intentionally **not** mounted under ``/api/``. Serving
agent-controlled HTML on the cookie-authenticated API path would give that
document the gptme-server origin *and* the ``gptme_auth`` cookie scope, so
preview JavaScript could invoke protected API routes as the user. Iframe
and WebSocket clients authenticate with the ``Path=/preview/`` auth cookie
(set alongside ``Path=/api/``) or via Traefik ForwardAuth in the cloud.

Route (HTTP)::

    ANY /preview/<port>/[<path>]           →  http://127.0.0.1:<port>/[<path>]

Route (WebSocket)::

    WS  /preview/<port>/[<path>]           →  ws://127.0.0.1:<port>/[<path>]
    (detected by ``Upgrade: websocket`` request header)

Route (with a ticket, for a page in a sandboxed iframe)::

    POST /api/v2/preview/<port>/ticket                      →  {ticket, path, ...}
    GET/WS /preview/<port>/~ticket/<ticket>/[<path>]        →  as above

gptme.ai cloud
--------------
This path is the *backend* of cloud previews, not a URL to hand to users.
Through the fleet host (``/api/v1/instances/{id}/preview/{port}/``) the
ingress requires an API bearer token, so a browser tab or iframe gets 401.
The user-facing URL is ``https://{port}-{instance_id}.gptme.dev/``: the owner
opens it from gptme.ai, which creates the route and signs the browser in, and
the ingress rewrites every path on that host to ``/preview/{port}/``. Serve the
app at ``/`` (no ``--base``). Inside an instance, ``/scripts/gptme-preview
<port>`` prints the link and the instance prompt documents the flow
(gptme/gptme-cloud#1066).

The CSP sandbox below applies on that host too: preview documents get an
opaque origin, so storage and cookies are unavailable, and module scripts or
``fetch()`` to the app itself need ``Access-Control-Allow-Origin: *`` (Vite:
``--cors``).

Security
--------
- Only loopback targets (``127.0.0.1``) — user-supplied hostnames are rejected
  (SSRF guard).
- Ports below 1024 are rejected (privileged).
- A small set of well-known ports are explicitly blocked (e.g. gptme-server
  itself on 5700, raw x11vnc on 5900).
- ``require_auth`` applied to every route.
- Browser WebSocket handshakes must come from the server's own origin or a
  ``--cors-origin``. Preview documents are sandboxed and so send
  ``Origin: null``, which is refused: any site can produce it.
- Under ``~ticket/<ticket>/`` the ticket is the only credential: the cookie and
  the origin are not looked at. It opens one port, for ``GET``, ``HEAD`` and
  WebSockets, and is worth nothing under ``/api/``. See ``preview_tickets``.
- HTML-like responses get ``Content-Security-Policy: sandbox`` *without*
  ``allow-same-origin``, so preview documents run in an opaque origin and
  cannot inherit API privileges. Upstream CSP is stripped so a malicious
  listener cannot opt back into ``allow-same-origin``.
- Upstream ``Set-Cookie`` / ``Clear-Site-Data`` are stripped so a preview
  service cannot overwrite the ``Path=/preview/`` auth cookie or wipe
  origin credentials.

noVNC / VNC
-----------
Interactive noVNC (websockify on :6080) is proxied via::

    /preview/6080/vnc.html
    /preview/6080/websockify   (WebSocket)

The ``ComputerPreview`` webui component shows it in a sandboxed iframe, where the
page can only load its scripts and connect through a ticket (see above).

Unreachable targets
-------------------
When nothing listens on the target port, browser navigations (``GET``/``HEAD``
preferring ``text/html``) get a readable 502 page that explains the situation
and retries for about a minute; API clients keep the JSON ``target unreachable``
error.

Design reference: gptme/gptme-cloud#910 (Option A — gptme-server sub-path proxy).
"""

from __future__ import annotations

import logging
import re
import select
import socket
import threading
import time
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qsl, quote, urlencode

import flask
import requests as req_lib
from requests.adapters import HTTPAdapter
from urllib3 import HTTPConnectionPool
from urllib3.connection import HTTPConnection
from werkzeug.wsgi import ClosingIterator

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

from ..util.url_redaction import redact_preview_tickets
from .auth import require_auth, validate_websocket_origin
from .devices import get_device
from .openapi_docs import ErrorResponse, PreviewTicketResponse, api_doc
from .preview_tickets import TICKET_IDLE_SECONDS, preview_tickets

logger = logging.getLogger(__name__)

preview_proxy_api = flask.Blueprint("preview_proxy_api", __name__)

# Ports below this threshold are rejected (privileged / system ports).
_MIN_ALLOWED_PORT: int = 1024
# Ports above 65535 are invalid.
_MAX_ALLOWED_PORT: int = 65535

# Ports explicitly blocked even above 1024 (well-known dangerous local services).
_BLOCKED_PORTS: frozenset[int] = frozenset(
    {
        5700,  # gptme-server itself — avoid self-proxy loops
        5900,  # x11vnc raw VNC — allow only via websockify/noVNC on 6080
    }
)

# Hop-by-hop headers that must not be forwarded end-to-end (RFC 7230 §6.1).
_HOP_BY_HOP: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

# Auth / identity headers must never be forwarded to loopback listeners.
# Local processes are untrusted; the server token authorizes every protected
# route.  Also drop identity/credential headers that forward-auth proxies
# commonly inject in front of the server (see _IDENTITY_HEADER_PREFIXES).
#
# Generic app-facing credential headers such as `x-api-key` are deliberately
# NOT stripped: gptme's server token travels in `Authorization`/`Cookie`, while
# `x-api-key` is a widely used app-level header that a preview app may
# legitimately expect from its own client.  Removing it would break those
# auth flows without protecting any gptme surface.
_IDENTITY_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "cookie",
        "proxy-authorization",
        "x-user-llm-api-key",
        "x-remote-user",
        "x-remote-email",
        # Authelia forward-auth headers.
        "remote-user",
        "remote-email",
        "remote-groups",
        "remote-name",
        "teleport-jwt-assertion",
    }
)

# Header-name prefixes used by forward-auth / identity-aware proxies to pass
# the authenticated user (and sometimes their token) to the upstream.
_IDENTITY_HEADER_PREFIXES: tuple[str, ...] = (
    "x-forwarded-",
    "x-auth-request-",
    "x-supabase-",
    # Signed identity assertions and access tokens (Cloudflare Access, Google
    # IAP, Pomerium, Authentik, AWS load balancer, Azure App Service, Vouch): a
    # listener could replay them against other apps behind the same proxy.
    "cf-access-",
    "x-goog-iap-",
    "x-goog-authenticated-user-",
    "x-pomerium-",
    "x-authentik-",
    "x-amzn-oidc-",
    "x-ms-token-",
    "x-ms-client-principal",
    "x-vouch-",
    # Identity only (Tailscale Serve, the auth proxies of Grafana and others).
    "tailscale-user-",
    "x-webauth-",
)

# Response headers that become invalid once requests.iter_content() has
# decoded a compressed body.  Flask recomputes Content-Length as needed.
_DECODED_RESPONSE_STRIP: frozenset[str] = frozenset(
    {
        "content-encoding",
        "content-length",
        "content-md5",
    }
)

# Upstream isolation headers are replaced — a malicious listener must not
# weaken or remove our sandbox CSP.
_ISOLATION_STRIP: frozenset[str] = frozenset(
    {
        "content-security-policy",
        "content-security-policy-report-only",
        "x-content-type-options",
        # Would let a preview page widen a service worker's scope to the
        # whole server origin.
        "service-worker-allowed",
        # Browsers apply these to the whole origin, not to the one page. The
        # reporting pair makes them send the address of every later request to
        # the server, with any ``?token=`` in it, to a collector of the
        # preview's choice.
        "nel",
        "report-to",
        "strict-transport-security",
        "alt-svc",
    }
)

# Cookie-setting / credential-clearing headers from untrusted upstreams
# must not reach the browser.  A preview service can otherwise overwrite
# gptme_auth (Path=/preview/) and 401 later preview requests, or wipe
# origin credentials via Clear-Site-Data.
_CREDENTIAL_RESPONSE_STRIP: frozenset[str] = frozenset(
    {
        "set-cookie",
        "set-cookie2",
        "clear-site-data",
    }
)

# Cache-policy headers are replaced.  A preview response is only reachable
# with the ``gptme_auth`` cookie, but a shared or browser cache that stores it
# would keep serving the page after the cookie is gone (or to another user of
# the same cache), so every preview response is ``private, no-store``.
_CACHE_POLICY_STRIP: frozenset[str] = frozenset(
    {
        "cache-control",
        "expires",
        "pragma",
    }
)

PREVIEW_CACHE_CONTROL = "private, no-store"

# Documents that can execute script.  Unique-origin sandbox them so they
# cannot call cookie-authenticated /api/ routes as the user.
_HTML_LIKE_MIME: frozenset[str] = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
        "image/svg+xml",
        "text/xml",
        "application/xml",
    }
)

# No allow-same-origin: that flag plus allow-scripts restores the parent
# origin and reopens the API-privilege hole this header exists to close.
PREVIEW_CSP_SANDBOX = (
    "sandbox allow-scripts allow-forms allow-modals "
    "allow-pointer-lock allow-popups allow-popups-to-escape-sandbox"
)


def _is_identity_header(name: str) -> bool:
    """Return True for credentials or trusted-identity headers."""
    lower = name.lower()
    if lower in _IDENTITY_HEADERS:
        return True
    return lower.startswith(_IDENTITY_HEADER_PREFIXES)


def _json_error(message: str, status: int) -> flask.Response:
    """Build a JSON error Response with an explicit status code.

    Returning ``(jsonify(...), status)`` is a tuple, which mypy rejects
    when the function is annotated as ``-> flask.Response``.
    """
    response = flask.jsonify({"error": message})
    response.status_code = status
    return response


_NOT_LISTENING_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "base-uri 'none'; form-action 'none'"
)

# Retry window of the "nothing is listening" page: poll every
# ``_RETRY_INTERVAL_MS`` for up to ``_RETRY_WINDOW_MS`` after the first failure.
_RETRY_INTERVAL_MS = 3000
_RETRY_WINDOW_MS = 60000

_NOT_LISTENING_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preview unavailable on port {port}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 36rem; margin: 4rem auto;
         padding: 0 1rem; line-height: 1.5; color: #222; }}
  code {{ background: #eee; padding: 0.1em 0.3em; border-radius: 3px; }}
  #status {{ color: #666; }}
</style>
</head>
<body>
<h1>Preview unavailable on port {port}</h1>
<p>The preview route exists, but the app at <code>127.0.0.1:{port}</code>
may not be running or is not responding correctly.</p>
<ul>
  <li>Start the app (it may still be booting), or check its logs for errors.</li>
  <li>Check that it listens on port <code>{port}</code> and on
      <code>127.0.0.1</code> or <code>0.0.0.0</code>.</li>
</ul>
<p id="status">This page retries automatically for a short while.
<noscript>Enable JavaScript or reload the page to retry.</noscript></p>
<script>
(function () {{
  var status = document.getElementById("status");
  var key = "gptme-preview-retry:" + location.pathname;
  var now = Date.now();
  var first = now;
  try {{
    var saved = JSON.parse(sessionStorage.getItem(key) || "null");
    // Keep counting only while a previous attempt happened recently, so a
    // later outage starts a fresh retry window.
    if (saved && now - saved.last < {interval} * 3) first = saved.first;
    sessionStorage.setItem(key, JSON.stringify({{first: first, last: now}}));
  }} catch (e) {{
    // Without persistent state, reloading would restart the deadline forever
    // (for example in an opaque-origin preview iframe).
    status.textContent = "Automatic retries unavailable. Reload the page once the app is running.";
    return;
  }}
  if (now - first >= {window}) {{
    status.textContent = "Gave up retrying. Reload the page once the app is running.";
    return;
  }}
  setTimeout(function () {{ location.reload(); }}, {interval});
}})();
</script>
</body>
</html>
"""


def _wants_html(request: flask.Request) -> bool:
    """Return True for browser navigations that prefer HTML over JSON.

    Only idempotent GET/HEAD requests qualify: the page reloads itself, which
    would not be safe for a request with a body.  ``*/*`` (fetch/XHR/curl
    defaults) keeps the JSON error.
    """
    if request.method not in ("GET", "HEAD"):
        return False
    return (
        request.accept_mimetypes.best_match(["application/json", "text/html"])
        == "text/html"
    )


def _not_listening_response(port: int) -> flask.Response:
    """Readable, self-retrying 502 page for an unavailable preview on *port*."""
    body = _NOT_LISTENING_TEMPLATE.format(
        port=port, interval=_RETRY_INTERVAL_MS, window=_RETRY_WINDOW_MS
    )
    response = flask.Response(body, status=502, mimetype="text/html")
    response.headers["Cache-Control"] = PREVIEW_CACHE_CONTROL
    response.headers["Content-Security-Policy"] = _NOT_LISTENING_CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _unreachable_response(port: int, exc: Exception) -> flask.Response:
    """502 for a refused/unreachable target: HTML page for browsers, JSON otherwise."""
    if _wants_html(flask.request):
        return _not_listening_response(port)
    return _json_error(f"target unreachable: {exc}", 502)


def _sanitize_query_string(qs: str) -> str:
    """Drop the deprecated ``token`` auth query param and tickets before forwarding.

    noVNC's page is told in its query where to connect, with the ticket. Only the
    page reads that; the app and the logs on the way there must not get it.
    """
    if not qs:
        return ""
    pairs = [
        (key, value)
        for key, value in parse_qsl(qs, keep_blank_values=True)
        if key.lower() != "token"
    ]
    return redact_preview_tickets(urlencode(pairs))


def _forward_request_headers(
    headers: Any,
    *,
    drop_accept_encoding: bool = False,
) -> dict[str, str]:
    """Copy request headers, stripping hop-by-hop, Host, and identity."""
    forwarded: dict[str, str] = {}
    for key, value in headers:
        lower = key.lower()
        if lower in _HOP_BY_HOP or lower == "host":
            continue
        if drop_accept_encoding and lower == "accept-encoding":
            continue
        if _is_identity_header(key):
            continue
        forwarded[key] = value
    if drop_accept_encoding:
        # Prevent requests from injecting Accept-Encoding: gzip, which would
        # make iter_content() decode a body whose Content-Encoding we must
        # then strip.  identity asks the upstream not to compress.
        forwarded["Accept-Encoding"] = "identity"
    return forwarded


def _forward_response_headers(headers: Any) -> list[tuple[str, str]]:
    """Copy upstream response headers, dropping hop-by-hop, decoded-body, isolation, cookies, cache policy."""
    skip = (
        _HOP_BY_HOP
        | _DECODED_RESPONSE_STRIP
        | _ISOLATION_STRIP
        | _CREDENTIAL_RESPONSE_STRIP
        | _CACHE_POLICY_STRIP
    )
    return [(key, value) for key, value in headers.items() if key.lower() not in skip]


# RFC 9110 token "/" token. Anything else (empty, garbage, or several types
# joined with "," by a repeated header) has no single type the proxy can vouch for.
_SINGLE_MEDIA_TYPE_RE = re.compile(r"[!#$%&'*+.^_`|~0-9a-z-]+/[!#$%&'*+.^_`|~0-9a-z-]+")


def _isolation_headers(content_type: str | None) -> list[tuple[str, str]]:
    """Return origin-isolation headers for a proxied response.

    HTML-like documents are unique-origin sandboxed so preview JavaScript
    cannot exercise the user's ``gptme_auth`` cookie against ``/api/``.
    """
    headers: list[tuple[str, str]] = [("X-Content-Type-Options", "nosniff")]
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    # Fail closed: sandbox unless there is exactly one well-formed media type.
    # An untyped body is served by Flask as text/html, a browser picks its own
    # type from a combined header, and it renders any +xml document (RSS, Atom,
    # MathML, ...) or XSL as XML, running XHTML scripts.
    if (
        "," in (content_type or "")
        or not _SINGLE_MEDIA_TYPE_RE.fullmatch(mime)
        or mime in _HTML_LIKE_MIME
        # Firefox and WebKit (Safari, the desktop app) render the text/html parts of
        # multipart/x-mixed-replace.
        or mime.startswith("multipart/")
        or mime.endswith("+xml")
        or mime == "text/xsl"
    ):
        headers.append(("Content-Security-Policy", PREVIEW_CSP_SANDBOX))
    return headers


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_port(port: int) -> str | None:
    """Return an error string if the port is disallowed, else ``None``."""
    if port < _MIN_ALLOWED_PORT:
        return f"port {port} is below the minimum allowed port ({_MIN_ALLOWED_PORT})"
    if port > _MAX_ALLOWED_PORT:
        return f"port {port} exceeds maximum ({_MAX_ALLOWED_PORT})"
    if port in _BLOCKED_PORTS:
        return f"port {port} is explicitly blocked"
    return None


def _is_websocket_upgrade(request: flask.Request) -> bool:
    """Return True when the HTTP request carries a WebSocket upgrade."""
    return (
        request.headers.get("Upgrade", "").lower() == "websocket"
        and "upgrade" in request.headers.get("Connection", "").lower()
    )


def _get_raw_client_socket(environ: dict[str, Any]) -> socket.socket | None:
    """Extract the raw client TCP socket from a WSGI environ dict.

    Works with Werkzeug (development server), gunicorn-gevent, and
    gunicorn-sync transports that back ``wsgi.input`` with a real socket.
    Returns ``None`` when the transport does not expose a raw socket
    (e.g. eventlet with a wrapped file object that has no ``_sock``).
    """
    # Werkzeug dev server exposes the socket directly.
    if "werkzeug.socket" in environ:
        return environ["werkzeug.socket"]
    # gunicorn exposes it under gunicorn.socket.
    if "gunicorn.socket" in environ:
        return environ["gunicorn.socket"]
    # Fall back: inspect wsgi.input for a backing socket object.
    wsgi_input = environ.get("wsgi.input")
    if wsgi_input is None:
        return None
    # gevent / gunicorn-gevent: wsgi.input.raw._sock
    raw = getattr(wsgi_input, "raw", None)
    if raw is not None:
        sock = getattr(raw, "_sock", None)
        if isinstance(sock, socket.socket):
            return sock
    # Simple case: wsgi.input._sock
    sock = getattr(wsgi_input, "_sock", None)
    if isinstance(sock, socket.socket):
        return sock
    return None


def _has_unsafe_request_target_chars(value: str) -> bool:
    """True when *value* has a control character, space or DEL.

    These must never reach a raw HTTP/1.1 request line: a bare CR, space or NUL
    lets a client rewrite the line the upstream parses. Werkzeug unquotes
    ``PATH_INFO`` before routing, so ``%0d``/``%20``/``%00`` arrive decoded.
    """
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value)


def _has_crlf_or_nul(value: str) -> bool:
    return any(ch in "\r\n\x00" for ch in value)


def _build_upstream_request_line(
    port: int,
    subpath: str,
    environ: dict[str, Any],
    *,
    query: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    """Build the raw HTTP/1.1 request bytes to forward to the upstream server.

    This includes the request line, all forwarded headers, and the
    double CRLF terminator.  The resulting bytes are sent verbatim over
    the upstream TCP socket so the upstream can complete the WebSocket
    handshake and then exchange frames with the browser.
    """
    method = environ.get("REQUEST_METHOD", "GET")
    path = "/" + subpath.lstrip("/")
    # An explicit query replaces the client's (callers that build their own
    # upstream query must not leak client-supplied parameters).
    qs = (
        query
        if query is not None
        else _sanitize_query_string(environ.get("QUERY_STRING", ""))
    )
    if qs:
        path = f"{path}?{qs}"
    http_version = environ.get("SERVER_PROTOCOL", "HTTP/1.1")

    for part in (method, path, http_version):
        if _has_unsafe_request_target_chars(part):
            raise ValueError("invalid character in upstream request line")

    lines: list[str] = [f"{method} {path} {http_version}"]
    # Client copies of headers we inject are dropped, so a client cannot
    # supply (or shadow) a value only the server is meant to set.
    injected = {k.lower() for k in (extra_headers or {})}
    for key, value in _forward_request_headers(flask.request.headers).items():
        if key.lower() in injected:
            continue
        lines.append(f"{key}: {value}")
    for key, value in (extra_headers or {}).items():
        lines.append(f"{key}: {value}")
    if any(_has_crlf_or_nul(line) for line in lines[1:]):
        raise ValueError("invalid character in upstream request header")
    lines.append(f"Host: 127.0.0.1:{port}")
    lines.append("Connection: Upgrade")
    lines.append("Upgrade: websocket")
    # Two trailing CRLFs: one ends the last header, one ends the header block.
    raw = "\r\n".join(lines) + "\r\n\r\n"
    return raw.encode("latin-1")


# Upper bound on a target's handshake response, and how long to wait for it.
_MAX_HANDSHAKE_BYTES = 65536
_HANDSHAKE_TIMEOUT = 30.0


def _read_handshake_response(target_sock: socket.socket) -> bytes | None:
    """Read the target's ``101`` response, without its origin-wide headers.

    Browsers store cookies and policies from a handshake response too, so it
    loses the same credential and isolation headers as an HTTP response. Bytes
    received after the header block (early WebSocket frames) are kept unchanged.

    Returns ``None`` for anything but a well-formed ``101``. That includes interim
    ``1xx`` responses, which would let a second, unfiltered block through.
    """
    deadline = time.monotonic() + _HANDSHAKE_TIMEOUT
    data = b""
    # A bare LF also ends a header line for browsers.
    while not (end := re.search(rb"\r?\n\r?\n", data)):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or len(data) >= _MAX_HANDSHAKE_BYTES:
            return None
        target_sock.settimeout(remaining)
        chunk = target_sock.recv(4096)
        if not chunk:
            return None
        data += chunk

    status, *lines = re.split(rb"\r\n|\n|\r", data[: end.start()])
    if not re.match(rb"HTTP/1\.[01] 101(?: |$)", status):
        return None
    kept = [status]
    dropping = False
    for line in lines:
        # A line starting with whitespace continues the previous header.
        if not line.startswith((b" ", b"\t")):
            name = line.split(b":", 1)[0].strip().lower().decode("latin-1")
            dropping = name in _CREDENTIAL_RESPONSE_STRIP | _ISOLATION_STRIP
        if not dropping:
            kept.append(line)
    return b"\r\n".join(kept) + b"\r\n\r\n" + data[end.end() :]


def _pump_bidirectional(
    client_sock: socket.socket,
    target_sock: socket.socket,
    device_id: str | None = None,
) -> None:
    """Forward bytes between *client_sock* and *target_sock* until both close.

    Spawns two daemon threads (one per direction) and blocks until both
    finish.  Each thread shuts down the write half of the opposite socket
    when the source side closes, which propagates EOF correctly. A tunnel opened
    by a paired device ends within a second of that device being removed.
    """

    def _pump(src: socket.socket, dst: socket.socket, label: str) -> None:
        try:
            while True:
                if device_id and get_device(device_id) is None:
                    break
                # Use select with a short timeout so we can notice if the
                # other thread already closed dst.
                ready, _, _ = select.select([src], [], [src], 1.0)
                if not ready:
                    continue
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    t_fwd = threading.Thread(
        target=_pump, args=(client_sock, target_sock, "client→target"), daemon=True
    )
    t_rev = threading.Thread(
        target=_pump, args=(target_sock, client_sock, "target→client"), daemon=True
    )
    t_fwd.start()
    t_rev.start()
    t_fwd.join()
    t_rev.join()


def _websocket_tunnel(
    port: int,
    subpath: str,
    environ: dict[str, Any],
    *,
    query: str | None = None,
    extra_headers: dict[str, str] | None = None,
    device_id: str | None = None,
) -> flask.Response:
    """Handle a WebSocket upgrade by opening a raw TCP tunnel to the target port.

    The tunnel ends when the paired device ``device_id`` (default: the one that
    authenticated this request) is removed. A route that authenticates some
    other way, such as a ticket, names the device itself.

    The function connects to ``127.0.0.1:{port}``, forwards the upgrade
    request, then pumps bytes bidirectionally until both sides close.

    Returns a 501 response when the WSGI transport does not expose a raw socket.
    Returns a 502 response when the target port is unreachable or does not
    answer the upgrade with ``101``.
    """
    client_sock = _get_raw_client_socket(environ)
    if client_sock is None:
        logger.warning(
            "preview_proxy: WS tunnel requested for port %d but WSGI transport "
            "does not expose a raw socket — falling back to 501",
            port,
        )
        return _json_error(
            "WebSocket tunnelling is not supported by this server transport. "
            "Run gptme-server under gunicorn-gevent or Werkzeug.",
            501,
        )

    try:
        raw_request = _build_upstream_request_line(
            port, subpath, environ, query=query, extra_headers=extra_headers
        )
    except ValueError:
        return _json_error("Invalid request path", 400)

    try:
        target_sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError as exc:
        logger.warning("preview_proxy: cannot connect to 127.0.0.1:%d — %s", port, exc)
        return _json_error(f"target unreachable: {exc}", 502)

    with target_sock:
        try:
            target_sock.sendall(raw_request)
            handshake = _read_handshake_response(target_sock)
        except OSError as exc:
            logger.warning("preview_proxy: WS handshake with port %d — %s", port, exc)
            handshake = None
        if handshake is None:
            return _json_error("target did not accept the WebSocket", 502)
        target_sock.settimeout(5)
        try:
            client_sock.sendall(handshake)
        except OSError:
            return flask.Response(status=101)  # the client is gone
        _pump_bidirectional(
            client_sock, target_sock, device_id or flask.g.get("device_id")
        )

    # The socket is already closed; the WSGI layer must not write any body.
    # Returning a minimal 101 response satisfies Flask's response contract even
    # though no bytes will actually be sent (the connection is gone).
    return flask.Response(status=101)


# How long an app may take to accept a connection and to start its answer.
_ANSWER_TIMEOUT = 30.0
# How long a started answer may be silent. A model thinks for minutes and an event
# stream can be quiet for longer, but a page that is gone must not hold its
# request thread for ever: that is only noticed when there is something to send.
_BODY_IDLE_TIMEOUT = 3600.0


class _PreviewConnection(HTTPConnection):
    """Waits longer for the body than ``requests``, which has one limit for both."""

    def getresponse(self) -> Any:
        # http.client lets go of the socket if the answer ends by closing it.
        sock = self.sock
        response = super().getresponse()
        sock.settimeout(_BODY_IDLE_TIMEOUT)
        return response


class _PreviewPool(HTTPConnectionPool):
    ConnectionCls = _PreviewConnection


class _PreviewAdapter(HTTPAdapter):
    def init_poolmanager(self, *args: Any, **kwargs: Any) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {"http": _PreviewPool}


def _iter_body(upstream: req_lib.Response) -> Iterator[bytes]:
    """The body, passed on as it arrives."""
    # urllib3 has read1() from 2.3 on.
    if upstream.raw.chunked or not hasattr(upstream.raw, "read1"):
        yield from upstream.iter_content(chunk_size=65536)
        return
    # iter_content() would wait for 64 KB or the end, so an event stream that
    # isn't chunked would show nothing until then.
    while chunk := upstream.raw.read1(65536, decode_content=True):
        yield chunk


def _http_stream_proxy(port: int, subpath: str) -> flask.Response:
    """Forward an HTTP request to ``127.0.0.1:{port}`` and stream the response."""
    qs = _sanitize_query_string(flask.request.query_string.decode("latin-1"))
    # Flask has decoded the path: a "#", "?" or "%" in a file name needs quoting.
    target_path = "/" + quote(subpath.lstrip("/"), safe="/:@!$&'()*+,;=~")
    if qs:
        target_path = f"{target_path}?{qs}"
    target_url = f"http://127.0.0.1:{port}{target_path}"

    # Drop Accept-Encoding so we prefer an uncompressed upstream body.
    # iter_content() still decodes if the upstream gzips anyway; response
    # Content-Encoding / Content-Length are stripped below so the browser
    # never sees a decoded body labeled as compressed.
    fwd_headers = _forward_request_headers(
        flask.request.headers, drop_accept_encoding=True
    )

    try:
        with req_lib.Session() as session:
            session.trust_env = False  # no http_proxy: the app is on this machine
            session.mount("http://", _PreviewAdapter())
            upstream = session.request(
                method=flask.request.method,
                url=target_url,
                headers=fwd_headers,
                data=flask.request.get_data(),
                stream=True,
                timeout=_ANSWER_TIMEOUT,
                allow_redirects=False,
            )
    except req_lib.exceptions.ConnectionError as exc:
        logger.debug("preview_proxy: upstream %s unreachable: %s", target_url, exc)
        return _unreachable_response(port, exc)
    except req_lib.exceptions.Timeout:
        return _json_error("upstream timed out", 504)

    response_headers = _forward_response_headers(upstream.headers)
    content_type = next(
        (value for key, value in response_headers if key.lower() == "content-type"),
        upstream.headers.get("Content-Type"),
    )
    response_headers.extend(_isolation_headers(content_type))
    response_headers.append(("Cache-Control", PREVIEW_CACHE_CONTROL))

    device_id = flask.g.get("device_id")  # not readable once the response streams

    def _generate() -> Iterator[bytes]:
        try:
            for chunk in _iter_body(upstream):
                if device_id and get_device(device_id) is None:
                    break  # the device was removed: no more of the response
                yield chunk
        finally:
            upstream.close()

    return flask.Response(
        _generate(),
        status=upstream.status_code,
        headers=response_headers,
        direct_passthrough=True,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

_PROXY_METHODS = ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"]


@preview_proxy_api.route(
    "/preview/<int:port>/",
    defaults={"subpath": ""},
    methods=_PROXY_METHODS,
)
@preview_proxy_api.route(
    "/preview/<int:port>/<path:subpath>",
    methods=_PROXY_METHODS,
)
# websocket=True: Werkzeug routes an Upgrade request as ws://, and the plain
# HTTP rules above reject it with WebsocketMismatch (400) before the view runs.
@preview_proxy_api.route(
    "/preview/<int:port>/",
    defaults={"subpath": ""},
    methods=["GET"],
    websocket=True,
)
@preview_proxy_api.route(
    "/preview/<int:port>/<path:subpath>",
    methods=["GET"],
    websocket=True,
)
@require_auth
def preview_proxy(port: int, subpath: str) -> flask.typing.ResponseReturnValue:
    """Proxy HTTP/WebSocket to a loopback port (Traefik Option A path)."""
    err = _check_port(port)
    if err:
        return _json_error(err, 400)

    if _is_websocket_upgrade(flask.request):
        if error := validate_websocket_origin():
            return error
        return _websocket_tunnel(port, subpath, flask.request.environ)

    return _http_stream_proxy(port, subpath)


@preview_proxy_api.route("/api/v2/preview/<int:port>/ticket", methods=["POST"])
@require_auth
@api_doc(
    summary="Get a preview ticket",
    description="Issue a ticket for showing one preview port in a sandboxed iframe. "
    "Such a page has no origin, so the browser sends no auth cookie with what it "
    "loads. Under the returned path the ticket stands in for it. Anyone who has the "
    "path can open that port until the ticket ends.",
    responses={200: PreviewTicketResponse, 400: ErrorResponse},
    parameters=[
        {
            "name": "port",
            "in": "path",
            "required": True,
            "schema": {"type": "integer"},
            "description": "Preview port",
        }
    ],
    tags=["preview"],
)
def preview_ticket(port: int) -> flask.typing.ResponseReturnValue:
    """Issue a ticket for one preview port."""
    if err := _check_port(port):
        return _json_error(err, 400)
    ticket = preview_tickets.issue(port)
    response = flask.jsonify(
        {
            "ticket": ticket,
            "path": f"/preview/{port}/~ticket/{ticket}/",
            "expires_in": TICKET_IDLE_SECONDS,
        }
    )
    response.headers["Cache-Control"] = PREVIEW_CACHE_CONTROL
    return response


# All methods, though only reading is allowed: one that is missing here would match
# the route above, which looks at the login and forwards the ticket to the app.
@preview_proxy_api.route(
    "/preview/<int:port>/~ticket/<ticket>/",
    defaults={"subpath": ""},
    methods=_PROXY_METHODS,
)
@preview_proxy_api.route(
    "/preview/<int:port>/~ticket/<ticket>/<path:subpath>",
    methods=_PROXY_METHODS,
)
@preview_proxy_api.route(
    "/preview/<int:port>/~ticket/<ticket>/",
    defaults={"subpath": ""},
    methods=["GET"],
    websocket=True,
)
@preview_proxy_api.route(
    "/preview/<int:port>/~ticket/<ticket>/<path:subpath>",
    methods=["GET"],
    websocket=True,
)
def preview_proxy_with_ticket(
    port: int, ticket: str, subpath: str
) -> flask.typing.ResponseReturnValue:
    """Proxy for a sandboxed page. No ``require_auth``: the ticket is the credential."""
    if flask.request.method not in ("GET", "HEAD"):
        response = _json_error("a preview ticket only allows GET and HEAD", 405)
        response.headers["Allow"] = "GET, HEAD"
        return response
    with ExitStack() as in_use:
        if not in_use.enter_context(preview_tickets.use(ticket, port)):
            return _json_error("invalid or expired preview ticket", 401)
        if err := _check_port(port):
            return _json_error(err, 400)
        if _is_websocket_upgrade(flask.request):
            return _websocket_tunnel(port, subpath, flask.request.environ)
        response = _http_stream_proxy(port, subpath)
        if response.direct_passthrough and flask.request.method == "GET":
            # The body is still to be sent, and an event stream can take hours. The
            # server closes the body itself: such a response gets no call_on_close.
            response.response = ClosingIterator(
                cast("Iterable[bytes]", response.response), in_use.pop_all().close
            )
    # Module scripts and fonts are CORS requests, and the page has no origin to
    # name. Nothing here depends on who asks, so any origin may read the answer.
    response.headers["Access-Control-Allow-Origin"] = "*"
    # The address holds the ticket: do not send it to sites the page links to.
    response.headers["Referrer-Policy"] = "no-referrer"
    return response
