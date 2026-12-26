"""
Authentication middleware for gptme-server.

Provides bearer token authentication for API access. Authentication is required
for every bind address unless explicitly disabled with ``GPTME_DISABLE_AUTH``.

Supports three authentication methods (checked in order):
1. Authorization header (preferred for normal API calls)
2. HttpOnly cookie (preferred for SSE/EventSource connections)
3. Query parameter (deprecated, kept for backward compatibility)
"""

import hashlib
import hmac
import logging
import os
import secrets
import time
from contextvars import ContextVar
from functools import wraps
from urllib.parse import urlsplit

import flask
from flask import jsonify, request
from flask.typing import ResponseReturnValue

from . import devices
from .openapi_docs import OkMessageResponse, api_doc

logger = logging.getLogger(__name__)

# Token storage (in-memory, generated on startup)
_server_token: str | None = None

# Auth state (enabled by default for every bind address)
_auth_enabled: bool = True

# Host-header validation state. This is normally redundant with bearer auth, but
# remains available when an operator explicitly disables auth and supplies an
# allow-list.
_host_validation_enabled: bool = False
_allowed_hosts: set[str] = set()

# Hostnames always allowed for loopback binds (any port).
_DEFAULT_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# Cookie configuration
AUTH_COOKIE_NAME = "gptme_auth"
AUTH_COOKIE_MAX_AGE = 86400  # 24 hours
# Dual path: /api/ for SSE and capability routes; /preview/ for iframe
# document/WebSocket requests. Preview HTML is never served under /api/
# (that would grant untrusted content the API cookie scope).
AUTH_COOKIE_PATHS: tuple[str, ...] = ("/api/", "/preview/")


# Methods that never change state; the cookie Origin check skips them.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
_DEFAULT_PORTS = {"http": 80, "https": 443}

# Blueprint for auth endpoints
auth_api = flask.Blueprint("auth_api", __name__)


def generate_token() -> str:
    """Generate a cryptographically secure random token.

    Returns:
        A URL-safe random string of 32+ characters.
    """
    return secrets.token_urlsafe(32)


def _extract_hostname(host_header: str) -> str:
    """Extract the hostname part (without port) from a Host header value.

    Handles IPv6 literals in brackets (``[::1]`` / ``[::1]:5700``) as well as
    plain hostnames and IPv4 addresses with an optional ``:port`` suffix. A
    trailing dot (the absolute-DNS root form, e.g. ``localhost.``) is stripped
    so that fully-qualified equivalents of an allowed host still match.

    Args:
        host_header: The raw Host header value (may include a port).

    Returns:
        The hostname portion, lowercased, with any port, IPv6 brackets, and a
        trailing root dot stripped.
    """
    value = host_header.strip()
    if value.startswith("["):
        # IPv6 literal: "[::1]" or "[::1]:5700"
        end = value.find("]")
        if end != -1:
            value = value[1:end]
        # else: malformed (no closing bracket) — fall through with raw value
    elif ":" in value:
        # Plain hostname or IPv4, optionally "host:port"
        value = value.rsplit(":", 1)[0]
    return _normalize_allowed_host(value)


def _normalize_allowed_host(name: str) -> str:
    """Normalize a hostname for allow-list comparison.

    Lowercases and strips a trailing absolute-DNS root dot so that both parsed
    Host headers and configured allow-list entries use the same canonical form
    (e.g. a configured ``gptme.local.`` matches an incoming ``Host: gptme.local``
    and vice versa).
    """
    return name.strip().removesuffix(".").lower()


def init_host_validation(
    host: str = "127.0.0.1", allowed_hosts: list[str] | None = None
) -> None:
    """Configure Host-header validation for DNS-rebinding hardening.

    Must be called after :func:`init_auth` (it reads ``_auth_enabled``).

    Validation is skipped while bearer auth is enabled. When
    ``GPTME_DISABLE_AUTH`` is explicitly set, the operator owns security (for
    example, gptme-cloud pods bind ``0.0.0.0`` behind an authenticated ingress),
    so validation remains disabled unless ``--allowed-hosts`` is also supplied.

    Args:
        host: The host the server is binding to. A concrete (non-wildcard)
            bind host is added to the allow-list so proxied setups work.
        allowed_hosts: Extra hostnames to allow (from ``--allowed-hosts``), for
            users who proxy their local server behind a hostname.
    """
    global _host_validation_enabled, _allowed_hosts

    extra = {_normalize_allowed_host(h) for h in (allowed_hosts or []) if h.strip()}

    # Auth enabled → bearer token gates access, no Host check needed.
    if _auth_enabled:
        _host_validation_enabled = False
        _allowed_hosts = set()
        return

    # Auth explicitly disabled via env (operator owns security). Skip the check
    # unless they opted into an explicit allow-list.
    disabled_via_env = os.environ.get("GPTME_DISABLE_AUTH", "").lower() in (
        "true",
        "1",
        "yes",
    )
    if disabled_via_env and not extra:
        _host_validation_enabled = False
        _allowed_hosts = set()
        return

    # GPTME_DISABLE_AUTH with an explicit allow-list. Enforce Host validation.
    allowed = set(_DEFAULT_ALLOWED_HOSTS)
    if host and host not in ("0.0.0.0", "::"):
        allowed.add(_normalize_allowed_host(host))
    allowed |= extra
    _allowed_hosts = allowed
    _host_validation_enabled = True


def validate_host():
    """Flask ``before_request`` hook enforcing Host-header validation.

    Returns a 403 JSON response for a disallowed Host, or ``None`` to let the
    request proceed. A no-op when validation is disabled (see
    :func:`init_host_validation`).
    """
    if not _host_validation_enabled:
        return None

    hostname = _extract_hostname(request.host or "")
    if hostname in _allowed_hosts:
        return None

    logger.warning("Rejected request with disallowed Host header: %r", request.host)
    return (
        jsonify(
            {
                "error": (
                    f"Host '{request.host}' is not allowed. The local gptme-server "
                    "validates the Host header to block DNS-rebinding attacks. "
                    "If this host is legitimate (e.g. a reverse proxy), allow it "
                    f"with: gptme-server serve --allowed-hosts {hostname}"
                )
            }
        ),
        403,
    )


def _forwarded_proto() -> str | None:
    """First ``X-Forwarded-Proto`` value, as sent by a TLS-terminating proxy.

    Trusting this header is safe for both uses in this module: a browser cannot
    attach it to a cross-origin request without a CORS preflight (it is not a
    safelisted header), and a client spoofing it on a direct connection only
    makes its own cookie ``Secure``.
    """
    value = request.headers.get("X-Forwarded-Proto", "")
    proto = value.split(",", 1)[0].strip().lower()
    return proto or None


def request_is_secure() -> bool:
    """Whether the client reached the server over TLS, including via a proxy."""
    return request.is_secure or _forwarded_proto() == "https"


def _normalize_origin(value: str | None) -> str | None:
    """Reduce an Origin/Referer/URL to ``scheme://host[:port]``.

    Default ports are dropped and scheme/host are lowercased so equivalent
    spellings compare equal. Returns ``None`` for ``null`` or anything without
    a scheme and host.
    """
    if not value:
        return None
    try:
        parts = urlsplit(value.strip())
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return None
    if not parts.scheme or not hostname:
        return None
    scheme = parts.scheme.lower()
    host = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        host = f"{host}:{port}"
    return f"{scheme}://{host}"


def _request_origin() -> str | None:
    """The origin the browser used to reach this server."""
    scheme = _forwarded_proto() or request.scheme
    return _normalize_origin(f"{scheme}://{request.host}")


def init_origin_check(app: flask.Flask, cors_origins: list[str] | None = None) -> None:
    """Configure which extra origins may make cookie-authenticated writes.

    Args:
        app: The app whose origin policy is being configured.
        cors_origins: The parsed ``--cors-origin`` list. A wildcard entry grants
            no trust: wildcard CORS never enables credentials.
    """
    app.config["COOKIE_TRUSTED_ORIGINS"] = {
        normalized
        for origin in (cors_origins or [])
        if origin != "*" and (normalized := _normalize_origin(origin))
    }


def get_trusted_origins(app: flask.Flask) -> set[str]:
    """Origins (besides the server's own) trusted by this app for cookie writes."""
    return set(app.config.get("COOKIE_TRUSTED_ORIGINS", ()))


def _is_trusted_origin(source: str | None) -> bool:
    """Whether *source* is the server's own origin or a configured one."""
    origin = _normalize_origin(source)
    return origin is not None and (
        origin == _request_origin() or origin in get_trusted_origins(flask.current_app)
    )


def validate_websocket_origin():
    """Reject a browser WebSocket handshake from another origin.

    The handshake is a ``GET``, so :func:`validate_cookie_origin` skips it, and
    browsers apply no CORS to WebSockets: without this check any same-site page
    could open one with the user's auth cookie. Call it from every WebSocket
    view that has no per-connection credential of its own.

    It also applies when auth is disabled, where the server cannot see whether a
    proxy authenticated the request with a cookie. Browsers always send
    ``Origin`` on a handshake, so a request without one is a non-browser client.
    A ``Bearer`` header is exempt because browsers cannot attach one.
    ``Origin: null`` (any sandboxed document) is rejected.

    Returns:
        A 403 response, or ``None`` to let the handshake proceed.
    """
    if request.headers.get("Authorization", "").lower().startswith("bearer"):
        return None
    source = request.headers.get("Origin")
    if source is None or _is_trusted_origin(source):
        return None

    logger.warning(
        "Rejected WebSocket handshake for %s from origin %r", request.path, source
    )
    return (
        jsonify(
            {
                "error": (
                    "Cross-origin WebSocket rejected: connect from the server's "
                    "own origin, or trust the origin with: "
                    "gptme-server serve --cors-origin <origin>"
                )
            }
        ),
        403,
    )


def validate_cookie_origin():
    """Flask ``before_request`` hook blocking cross-origin cookie-auth writes.

    ``SameSite=Lax`` does not stop *same-site* pages (any other port on the same
    host, since cookies ignore ports) from sending the auth cookie, and
    ``multipart/form-data`` / ``text/plain`` POSTs need no CORS preflight. So a
    state-changing request authenticated only by the cookie must come from the
    server's own origin or a configured ``--cors-origin``.

    Requests carrying a ``Bearer`` Authorization header are exempt (a forged
    browser request cannot set one), as are requests with neither ``Origin``
    nor ``Referer`` (non-browser clients; browsers send ``Origin`` on every
    ``POST``/``PUT``/``PATCH``/``DELETE`` issued by ``fetch`` or a form).
    Other schemes are not exempt: browsers attach cached ``Basic`` credentials
    (e.g. from a reverse proxy) to forged requests too, and such a request is
    authenticated by the cookie (see ``require_auth``).
    """
    if not _auth_enabled or request.method in _SAFE_METHODS:
        return None
    if request.headers.get("Authorization", "").lower().startswith("bearer"):
        return None
    # Any of the values may authenticate the request (see ``require_auth``): an
    # empty one in front, set by another port, must not skip this check.
    if not any(request.cookies.getlist(AUTH_COOKIE_NAME)):
        return None

    origin_header = request.headers.get("Origin")
    referer_header = request.headers.get("Referer")
    if origin_header is None and not referer_header:
        return None

    source = origin_header if origin_header is not None else referer_header
    if _is_trusted_origin(source):
        return None

    logger.warning(
        "Rejected cookie-authenticated %s %s from origin %r",
        request.method,
        request.path,
        source,
    )
    return (
        jsonify(
            {
                "error": (
                    "Cross-origin request rejected: cookie-authenticated "
                    "state-changing requests must come from the server's own "
                    "origin. Send an Authorization header, or trust the origin "
                    "with: gptme-server serve --cors-origin <origin>"
                )
            }
        ),
        403,
    )


def get_server_token() -> str | None:
    """Get the server authentication token from environment.

    If GPTME_SERVER_TOKEN is not set, auto-generates a secure token
    for the server session with a warning.

    Returns:
        The current server token from GPTME_SERVER_TOKEN env var,
        or an auto-generated token if not configured.
    """
    global _server_token
    if _server_token is None:
        # Check environment variable
        env_token = os.environ.get("GPTME_SERVER_TOKEN")
        if env_token:
            _server_token = env_token
            logger.info("Using token from GPTME_SERVER_TOKEN environment variable")
        else:
            # Auto-generate secure token if not configured
            _server_token = generate_token()
            logger.warning("=" * 60)
            logger.warning("⚠️  AUTO-GENERATED TOKEN (Security Notice)")
            logger.warning("=" * 60)
            logger.warning(f"Token: {_server_token}")
            logger.warning("")
            logger.warning(
                "GPTME_SERVER_TOKEN was not set, so a random token was generated."
            )
            logger.warning("This token is only valid for this server session.")
            logger.warning("")
            logger.warning("For persistent authentication, set GPTME_SERVER_TOKEN:")
            logger.warning("  export GPTME_SERVER_TOKEN=your-secret-token")
            logger.warning("  gptme-server serve")
            logger.warning("=" * 60)
    return _server_token


def set_server_token(token: str) -> None:
    """Set the server authentication token.

    Args:
        token: The token to set.
    """
    global _server_token
    _server_token = token
    logger.info("Server token updated")


def _sign_auth_cookie(server_token: str, scope: str, expires: str) -> str:
    message = f"gptme-auth-cookie:{scope}:{expires}".encode()
    return hmac.new(server_token.encode("utf-8"), message, hashlib.sha256).hexdigest()


def _make_auth_cookie(server_token: str, scope: str) -> str:
    """Cookie value for *scope* (one of ``AUTH_COOKIE_PATHS``).

    Browsers send cookies to every port on the host, so any other local server
    can receive this value. It must therefore never be the server token: it is
    signed with the token, expires, and only works as a cookie on *scope*.
    """
    expires = str(int(time.time()) + AUTH_COOKIE_MAX_AGE)
    return f"{expires}.{_sign_auth_cookie(server_token, scope, expires)}"


def _device_cookie_secret(device: dict) -> str:
    """Signing secret of a device cookie.

    Not the stored hash alone: whoever reads ``devices.json`` must not be able to
    forge a cookie. Not the server token either: that is new at every start, and
    an open tab would lose its event stream when the server restarts. Removing
    the device still ends its cookies at the next request.
    """
    return f"{devices.cookie_secret()}:{device['key_hash']}"


def _make_device_cookie(device: dict, scope: str) -> str:
    """Like :func:`_make_auth_cookie`, bound to one device."""
    expires = str(int(time.time()) + AUTH_COOKIE_MAX_AGE)
    secret = _device_cookie_secret(device)
    return f"{device['id']}:{expires}.{_sign_auth_cookie(secret, scope, expires)}"


def _cookie_matches(secret: str, value: str) -> bool:
    """Whether *value* (``expires.signature``) is unexpired, for the requested path."""
    expires, _, signature = value.partition(".")
    if not (expires.isascii() and expires.isdigit() and signature.isascii()):
        return False
    scope = "/preview/" if request.path.startswith("/preview/") else "/api/"
    expected = _sign_auth_cookie(secret, scope, expires)
    # Check the signature first: it bounds ``expires`` to values we issued.
    return secrets.compare_digest(signature, expected) and time.time() < int(expires)


def _is_valid_auth_cookie(value: str, server_token: str) -> bool:
    """Whether *value* is an unexpired cookie issued for the requested path."""
    device_id, is_device, value = value.rpartition(":")
    secret = server_token
    if is_device:
        device = devices.get_device(device_id)
        if device is None:
            return False
        secret = _device_cookie_secret(device)
    if not _cookie_matches(secret, value):
        return False
    if is_device:
        flask.g.device_id = device_id
        devices.touch_device(device_id)
    return True


# Set while is_authenticated() probes a request that stays reachable without a
# token. Credentials that are absent or not ours are an expected anonymous call
# there. A wrong token still logs as a failure wherever it came from, cookies
# included: a script can guess through any of them.
_probing: ContextVar[bool] = ContextVar("gptme_auth_probing", default=False)


def _log_denied(message: str) -> None:
    """Log a rejected request, quietly when the caller is only probing."""
    (logger.debug if _probing.get() else logger.warning)(message)


def _is_cookie_of_removed_device(value: str) -> bool:
    """A genuine cookie of a device that was removed (so it can be told why)."""
    device_id, is_device, value = value.rpartition(":")
    device = devices.get_removed_device(device_id) if is_device else None
    return device is not None and _cookie_matches(_device_cookie_secret(device), value)


def _device_removed_response():
    logger.warning("Request from a removed device")
    return (
        jsonify(
            {
                "error": "This device was removed from this server. "
                "Pair it again to use it.",
                "code": "device_removed",
            }
        ),
        401,
    )


def require_auth(f):
    """Decorator to require bearer token authentication.

    Authentication is required for every bind address unless explicitly
    disabled with ``GPTME_DISABLE_AUTH``.

    Checks authentication in order of preference:
    1. Authorization header (most secure, use for normal API calls)
    2. HttpOnly cookie (secure, use for SSE/EventSource connections)
    3. Query parameter (deprecated, kept for backward compatibility)

    Returns:
        Decorated function that validates bearer token before execution.

    Raises:
        401 Unauthorized: Missing or invalid authentication credentials.
    """

    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Skip authentication only after an explicit operator override.
        if not _auth_enabled:
            return f(*args, **kwargs)

        server_token = get_server_token()
        if not server_token:
            logger.error("Server token not available but auth is enabled")
            return jsonify({"error": "Authentication system error"}), 500

        # 1. Check Authorization header (preferred method)
        auth_header = request.headers.get("Authorization")
        token = None
        foreign_scheme: str | None = None

        if auth_header:
            try:
                scheme, token = auth_header.split(" ", 1)
            except ValueError:
                _log_denied("Invalid Authorization header format")
                return jsonify({"error": "Invalid authorization header format"}), 401
            if scheme.lower() != "bearer":
                # Not ours: e.g. a basic-auth reverse proxy in front of the
                # server, whose cached credentials browsers attach to
                # EventSource requests. Fall through to the cookie/query token.
                foreign_scheme = scheme
                token = None
            elif not token:
                return jsonify({"error": "Missing bearer credentials"}), 401

        # 2. Check HttpOnly cookie (for SSE/EventSource connections)
        removed_cookie = False
        if not token:
            # Browsers share cookies across ports, so another page on this host
            # can add a value of the same name, and theirs may come first.
            for value in request.cookies.getlist(AUTH_COOKIE_NAME):
                if _is_valid_auth_cookie(value, server_token):
                    logger.debug("Using cookie authentication")
                    flask.g.authenticated_by_cookie = True
                    return f(*args, **kwargs)
                # A later cookie may still be valid, so answer after the loop.
                removed_cookie = removed_cookie or _is_cookie_of_removed_device(value)
                # Cookies set by older versions hold the raw token until the
                # webui replaces them; it is compared below.
                if token is None or secrets.compare_digest(
                    value.encode("utf-8"), server_token.encode("utf-8")
                ):
                    token = value

        # 3. Query parameter fallback (deprecated, kept for backward compat)
        if not token:
            token = request.args.get("token")
            if token:
                logger.debug(
                    "Using query parameter authentication (deprecated, use cookie)"
                )

        if not token:
            if foreign_scheme:
                _log_denied(f"Invalid authentication scheme: {foreign_scheme}")
                return jsonify({"error": "Invalid authentication scheme"}), 401
            _log_denied("Missing authentication credentials")
            return jsonify({"error": "Missing authentication credentials"}), 401

        # WSGI exposes raw Authorization header bytes as Latin-1 text. Query
        # parameters and cookies have already been decoded by Werkzeug.
        token_bytes = token.encode("utf-8")
        expected = [server_token.encode("utf-8")]
        if auth_header:
            try:
                token_bytes = token.encode("latin-1")
            except UnicodeEncodeError:
                pass  # In-process clients can supply Unicode header values.
            # Some clients send Latin-1 header bytes, others send UTF-8.
            try:
                expected.append(server_token.encode("latin-1"))
            except UnicodeEncodeError:
                pass  # Tokens outside Latin-1 require UTF-8.

        # compare_digest only accepts ASCII when comparing strings.
        if not any(secrets.compare_digest(token_bytes, value) for value in expected):
            # A paired device has a key of its own.
            device, was_removed = devices.find_device(token)
            if device is not None:
                flask.g.device_id = device["id"]
                devices.touch_device(device["id"])
                return f(*args, **kwargs)
            if was_removed or removed_cookie:
                return _device_removed_response()
            logger.warning("Invalid or expired token")
            return jsonify({"error": "Invalid or expired token"}), 401

        return f(*args, **kwargs)

    return decorated_function


def is_authenticated() -> bool:
    """Whether the current request would pass :func:`require_auth`.

    For endpoints that stay reachable without a token, so clients can probe a
    server before they authenticate, but that return deployment detail only to
    authenticated callers.

    Runs the real decorator over a no-op so the accepted credentials (bearer
    header, cookie, deprecated query parameter, and the Latin-1 header-byte
    handling) can never drift from :func:`require_auth`. A request without a
    token is logged at debug level, since an anonymous probe is expected; a wrong
    token still logs a warning.
    """
    granted: list[bool] = []

    @require_auth
    def _probe() -> None:
        granted.append(True)

    token = _probing.set(True)
    try:
        _probe()
    finally:
        _probing.reset(token)
    return bool(granted)


def init_auth(host: str = "127.0.0.1", display: bool = True) -> str | None:
    """Initialize authentication system.

    Args:
        host: The host address the server is binding to.
        display: Whether to display the token in logs (default: True).

    Returns:
        The server token, or ``None`` when auth is explicitly disabled.
    """
    global _auth_enabled

    # Check if auth is explicitly disabled via environment variable
    if os.environ.get("GPTME_DISABLE_AUTH", "").lower() in ("true", "1", "yes"):
        _auth_enabled = False
        if display:
            logger.info("=" * 60)
            logger.info("gptme-server (Auth Disabled)")
            logger.info("=" * 60)
            logger.info(f"Binding to: {host}")
            logger.info("Authentication: DISABLED (via GPTME_DISABLE_AUTH)")
            logger.info("")
            logger.info("⚠️  WARNING: Server is accessible without authentication!")
            logger.info(
                "Only use this in environments with external auth (e.g., k8s ingress)"
            )
            logger.info("=" * 60)
        return None

    # Require authentication for every bind address, including loopback. A local
    # process is not inherently trusted and must prove possession of the token.
    _auth_enabled = True
    token = get_server_token()

    if display and token:
        # Check if token is from environment or auto-generated
        env_token = os.environ.get("GPTME_SERVER_TOKEN")
        logger.info("=" * 60)
        logger.info("gptme-server Authentication")
        logger.info("=" * 60)
        if env_token:
            # Never log it: whoever set it has it, and logs get shared.
            logger.info("Authentication is ENABLED (token from environment)")
            logger.info("Change token with: GPTME_SERVER_TOKEN=xxx gptme-server serve")
        else:
            logger.info("Authentication is ENABLED (auto-generated token)")
            logger.info("See warning above for the generated token.")
        logger.info("")
        logger.info("Retrieve current token: gptme-server token")
        logger.info("Pair a phone or another browser: gptme-server pair")
        logger.info("=" * 60)

    return token


@auth_api.route("/api/v2/auth/cookie", methods=["POST"])
@require_auth
@api_doc(
    summary="Set auth cookie",
    description=(
        "Set an HttpOnly authentication cookie from a valid Bearer token, so "
        "SSE/EventSource connections need no query-parameter token."
    ),
    responses={200: OkMessageResponse},
    tags=["auth"],
)
def set_auth_cookie():
    """Set an HttpOnly authentication cookie.

    Requires a valid Bearer token in the Authorization header.
    Sets an HttpOnly cookie that will be sent automatically with
    subsequent requests, including SSE/EventSource connections.

    This eliminates the need for query parameter authentication,
    which exposes tokens in URLs and logs.

    Returns:
        200 with success message and Set-Cookie header.
    """
    if flask.g.get("authenticated_by_cookie"):
        # A leaked cookie must not be able to outlive its expiry by renewing.
        return jsonify({"error": "Setting the auth cookie requires the token"}), 403

    server_token = get_server_token()
    if not server_token:
        return jsonify({"error": "Authentication system error"}), 500

    device_id = flask.g.get("device_id")
    device = devices.get_device(device_id) if device_id else None
    if device_id and device is None:  # removed while this request was running
        return jsonify({"error": "This device was removed from this server."}), 401
    response = jsonify({"ok": True, "message": "Auth cookie set"})
    for cookie_path in AUTH_COOKIE_PATHS:
        response.set_cookie(
            AUTH_COOKIE_NAME,
            _make_device_cookie(device, cookie_path)
            if device
            else _make_auth_cookie(server_token, cookie_path),
            max_age=AUTH_COOKIE_MAX_AGE,
            httponly=True,
            samesite="Lax",
            secure=request_is_secure(),
            path=cookie_path,
        )
    logger.info("Auth cookie set for client")
    return response


@auth_api.route("/api/v2/auth/cookie", methods=["DELETE"])
@api_doc(
    summary="Clear auth cookie",
    description="Clear the authentication cookie (logout).",
    responses={200: OkMessageResponse},
    tags=["auth"],
)
def clear_auth_cookie():
    """Clear the authentication cookie (logout).

    Returns:
        200 with success message and expired Set-Cookie header.
    """
    response = jsonify({"ok": True, "message": "Auth cookie cleared"})
    for cookie_path in AUTH_COOKIE_PATHS:
        response.delete_cookie(
            AUTH_COOKIE_NAME,
            path=cookie_path,
            secure=request_is_secure(),
            samesite="Lax",
        )
    logger.info("Auth cookie cleared for client")
    return response


def _only_with_server_token(f):
    """Pairing and removing devices need the server token itself.

    A device key (or a cookie made from one) must not be able to mint a spare
    device that outlives its own removal.
    """

    @wraps(f)
    def decorated(*args, **kwargs):
        if not _auth_enabled:
            # A key paired now would outlive the no-auth window.
            return jsonify({"error": "Pairing needs authentication to be enabled"}), 403
        if flask.g.get("device_id") or flask.g.get("authenticated_by_cookie"):
            return (
                jsonify(
                    {
                        "error": "Managing devices requires the server token, "
                        "not a device key"
                    }
                ),
                403,
            )
        return f(*args, **kwargs)

    return decorated


@auth_api.route("/api/v2/auth/pairing-code", methods=["POST"])
@require_auth
@_only_with_server_token
@api_doc(
    summary="Make a pairing code",
    description=(
        "Make a short code (valid five minutes, usable once) that pairs one "
        "more device. Only a request that already has access can ask for it."
    ),
    tags=["auth"],
)
def make_pairing_code() -> ResponseReturnValue:
    try:
        code, ttl = devices.create_pairing_code()
    except OSError as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"code": devices.format_code(code), "expires_in": ttl})


@auth_api.route("/api/v2/auth/pair", methods=["POST"])
@api_doc(
    summary="Pair a device",
    description=(
        "Trade a pairing code for a key that belongs to this device alone. "
        "Five wrong codes void every pending code."
    ),
    tags=["auth"],
)
def pair_device() -> ResponseReturnValue:
    if not _auth_enabled:
        return jsonify({"error": "Pairing needs authentication to be enabled"}), 403
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("code"), str):
        return jsonify({"error": "Send a JSON body with the pairing code"}), 400
    name = body.get("name")
    paired = devices.redeem_pairing_code(
        body["code"], name if isinstance(name, str) else ""
    )
    if paired is None:
        logger.warning("Pairing refused: wrong or expired code")
        return (
            jsonify(
                {
                    "error": "That code is wrong or has expired. "
                    "Ask for a new one on the computer.",
                    "code": "pairing_refused",
                }
            ),
            401,
        )
    device_id, key = paired
    logger.info("Device paired: %s", device_id)
    return jsonify({"device_id": device_id, "key": key})


@auth_api.route("/api/v2/auth/devices", methods=["GET"])
@require_auth
@_only_with_server_token
@api_doc(
    summary="List paired devices",
    description="The devices paired with this server and when each was last here.",
    tags=["auth"],
)
def list_paired_devices() -> ResponseReturnValue:
    return jsonify({"devices": devices.list_devices()})


@auth_api.route("/api/v2/auth/devices/<device_id>", methods=["DELETE"])
@require_auth
@_only_with_server_token
@api_doc(
    summary="Remove a paired device",
    description="End a device: its next request is refused.",
    tags=["auth"],
)
def remove_paired_device(device_id: str) -> ResponseReturnValue:
    try:
        found = devices.remove_device(device_id)
    except OSError:
        return jsonify(
            {"error": "Could not save the removal; the device is still paired"}
        ), 500
    if not found:
        return jsonify({"error": "No such device"}), 404
    logger.info("Device removed: %s", device_id)
    return jsonify({"ok": True})
