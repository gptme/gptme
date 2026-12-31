"""Grok Subscription Provider.

Enables use of SuperGrok/SuperGrok-Heavy subscriptions with gptme through
the grok-build CLI proxy, using OAuth tokens from the grok CLI.

The grok CLI (https://grok.com) stores OAuth tokens at ~/.grok/auth.json.
This provider reads those tokens and authenticates with the grok-build
subscription proxy (cli-chat-proxy.grok.com), which is the same endpoint
used by other SuperGrok harnesses (e.g. openclaw, pi). The access token
scope ``api:access`` explicitly authorizes this endpoint.

Prerequisite: Install and authenticate the grok CLI first:
    1. Install: download from https://grok.com/download or ``pip install grok-cli``
    2. Login: ``grok login``
    3. Use:   ``gptme --model grok-subscription/grok-4.6``

Or authenticate directly via gptme (opens grok.com in browser):
    ``gptme auth grok-subscription``

NOTICE: For personal development use with your own SuperGrok subscription.
For production or multi-user applications, use the xAI Platform API (``xai``
provider) with an API key from console.x.ai.

Endpoint: https://cli-chat-proxy.grok.com/v1 (subscription proxy, OpenAI-compatible)
"""

import contextlib
import json
import logging
import os
import stat
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from ..credentials import get_credentials_dir
from ..util.file_write import fsync_directory, write_private_text
from ..util.loopback_server import LoopbackHTTPServer
from .oauth_signin import (
    CANCEL_POLL_S,
    CANCEL_READ_TIMEOUT_S,
    DeferSave,
    raise_if_cancelled,
)

logger = logging.getLogger(__name__)

# xAI OAuth configuration (same client ID as grok CLI)
OAUTH_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
OAUTH_ISSUER = "https://auth.x.ai"
OAUTH_TOKEN_URL = f"{OAUTH_ISSUER}/oauth2/token"
OAUTH_AUTH_URL = f"{OAUTH_ISSUER}/oauth2/authorize"
OAUTH_CALLBACK_PORT = (
    1456  # local port for OAuth callback (1455 is openai-subscription's)
)
OAUTH_SCOPES = "openid profile email offline_access grok-cli:access api:access"

# Subscription proxy endpoint (used by SuperGrok harnesses; requires api:access scope)
GROK_PROXY_URL = "https://cli-chat-proxy.grok.com/v1"

# Minimum grok CLI version accepted by the proxy; passed via x-grok-client-version header
GROK_CLIENT_VERSION = "1.0.13"

# grok CLI auth storage key format: "{issuer}::{client_id}"
GROK_AUTH_KEY = f"{OAUTH_ISSUER}::{OAUTH_CLIENT_ID}"


def _get_grok_cli_auth_path() -> Path:
    """Get path to grok CLI auth file."""
    return Path.home() / ".grok" / "auth.json"


def _get_token_storage_path() -> Path:
    """Get path to store gptme-managed grok subscription tokens."""
    token_dir = get_credentials_dir() / "oauth"
    return token_dir / "grok_subscription.json"


@dataclass
class SubscriptionAuth:
    """Authentication state for grok subscription."""

    access_token: str
    refresh_token: str | None
    expires_at: float


# Global auth state (in-memory cache)
_auth: SubscriptionAuth | None = None
_auth_lock = threading.Lock()


@contextlib.contextmanager
def _refresh_file_lock(path: Path) -> Iterator[None]:
    """Serialize token reload+refresh+writeback across processes via a sidecar lock file."""
    import fcntl

    lock_path = path.parent / (path.name + ".lock")
    lock_fd = open(lock_path, "a", encoding="utf-8")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            lock_fd.close()


def _parse_expires_at(expires_at_str: str) -> float:
    """Parse ISO 8601 expiry string to Unix timestamp."""
    try:
        import re
        from datetime import datetime

        # Python's fromisoformat supports up to 6 decimal places (microseconds).
        # Grok CLI stores nanoseconds (9 digits) — truncate the excess.
        normalized = re.sub(r"(\.\d{6})\d+", r"\1", expires_at_str)
        dt = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
        return dt.timestamp()
    except (ValueError, AttributeError):
        return 0.0  # treat unparseable expiry as already-expired to force refresh


def _find_grok_cli_key(data: dict) -> str | None:
    """Return the grok CLI auth.json key holding our OAuth client's entry.

    Prefers the exact ``GROK_AUTH_KEY``, then falls back to any key that embeds
    our exact client ID. We check the client ID (not the issuer URL) so we only
    accept tokens issued for this application, never tokens from unrelated
    OAuth clients that happen to share the same issuer domain.

    Loading and write-back must use the same lookup: otherwise a refresh spends
    the refresh token from a variant key but never writes the new one back.
    """
    if isinstance(data.get(GROK_AUTH_KEY), dict):
        return GROK_AUTH_KEY
    for key, value in data.items():
        if OAUTH_CLIENT_ID in key and isinstance(value, dict):
            logger.debug("Using alternate grok auth key %r", key)
            return key
    return None


def _load_grok_cli_tokens_with_key() -> tuple[str, SubscriptionAuth] | None:
    """Load grok CLI tokens together with the auth.json key they came from.

    The key is needed by the write-back path so a refresh only ever updates the
    entry it was loaded from — never a newer login stored under another key.
    """
    grok_path = _get_grok_cli_auth_path()
    if not grok_path.exists():
        return None

    try:
        data = json.loads(grok_path.read_text(encoding="utf-8"))

        key = _find_grok_cli_key(data)
        entry = data.get(key) if key is not None else None

        if key is None or entry is None:
            logger.warning(
                "Expected grok auth key %r not found; "
                "run 'grok login' or 'gptme auth grok-subscription' to authenticate",
                GROK_AUTH_KEY,
            )
            return None

        access_token = entry.get("key")
        if not access_token:
            return None

        return key, SubscriptionAuth(
            access_token=access_token,
            refresh_token=entry.get("refresh_token"),
            expires_at=_parse_expires_at(entry.get("expires_at", "")),
        )
    except Exception as e:
        logger.debug(f"Failed to load grok CLI tokens: {e}")
        return None


def _load_grok_cli_tokens() -> SubscriptionAuth | None:
    """Load tokens from grok CLI auth file (~/.grok/auth.json).

    The grok CLI stores tokens as a dict keyed by "{issuer}::{client_id}".
    Each entry has: key (access token), refresh_token, expires_at (ISO 8601).

    Falls back to any key that contains our exact client ID, so variant issuer
    URL formats are handled while ensuring we never use a token belonging to a
    different OAuth client or account.
    """
    loaded = _load_grok_cli_tokens_with_key()
    return loaded[1] if loaded is not None else None


def _load_stored_tokens() -> SubscriptionAuth | None:
    """Load tokens stored by gptme (from a previous ``gptme auth grok-subscription``)."""
    try:
        token_path = _get_token_storage_path()
        data = json.loads(token_path.read_text(encoding="utf-8"))
        return SubscriptionAuth(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token"),
            expires_at=float(data["expires_at"]),
        )
    except Exception as e:
        logger.debug(f"Failed to load stored grok tokens: {e}")
        return None


def _save_tokens(auth: SubscriptionAuth) -> None:
    """Save tokens to gptme's token storage."""
    token_path = _get_token_storage_path()
    token_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "access_token": auth.access_token,
        "refresh_token": auth.refresh_token,
        "expires_at": auth.expires_at,
    }
    write_private_text(token_path, json.dumps(data, indent=2))
    logger.debug(f"Saved grok subscription tokens to {token_path}")


def _update_grok_cli_tokens(
    auth: SubscriptionAuth,
    *,
    source_key: str | None = None,
    expected_refresh_token: str | None = None,
    _locked: bool = False,
) -> None:
    """Write refreshed tokens back to grok CLI auth file to keep them in sync.

    ``source_key`` is the auth.json key the refreshed session was loaded from.
    When given, the write is confined to that entry and skipped if the entry no
    longer holds ``expected_refresh_token`` — otherwise a ``grok login`` that
    lands a fresh session while we refresh would be overwritten with our older
    tokens. Without it we fall back to the loader's key lookup.

    Uses a separate .lock file as the flock target so the lock inode stays
    constant across os.replace() calls (locking auth.json directly is unsafe
    because os.replace() swaps the inode, releasing concurrent flocks).
    """
    import tempfile

    grok_path = _get_grok_cli_auth_path()
    if not grok_path.exists():
        return

    tmp_path: Path | None = None
    lock_ctx = contextlib.nullcontext() if _locked else _refresh_file_lock(grok_path)
    try:
        with lock_ctx:
            if not grok_path.exists():
                return
            data = json.loads(grok_path.read_text(encoding="utf-8"))
            key = source_key if source_key is not None else _find_grok_cli_key(data)
            if key is None or key not in data:
                return
            entry = data[key]
            if (
                expected_refresh_token is not None
                and entry.get("refresh_token") != expected_refresh_token
            ):
                logger.debug(
                    "grok auth entry %r changed since load; not overwriting", key
                )
                return

            from datetime import datetime, timezone

            dt = datetime.fromtimestamp(auth.expires_at, tz=timezone.utc)
            entry["key"] = auth.access_token
            entry["expires_at"] = dt.strftime("%Y-%m-%dT%H:%M:%S.%f000Z")
            if auth.refresh_token:
                entry["refresh_token"] = auth.refresh_token

            # Stage privately: a plain ``write_text`` creates the temp file at
            # 0666 & ~umask (0644 under the usual 022), and ``os.replace`` then
            # installs that inode, permanently widening ~/.grok/auth.json and
            # exposing the live refresh token to other local users. Keep the
            # destination's owner bits, drop any group/other read access.
            existing_mode = stat.S_IMODE(grok_path.stat().st_mode) & 0o600
            # ``mkstemp`` picks a fresh name on every save (0600, O_EXCL), so a
            # temp file left by a crashed run with a reused PID cannot make
            # this write-back fail after the old refresh token was spent.
            fd, tmp_name = tempfile.mkstemp(
                prefix=f"{grok_path.name}.tmp.", dir=grok_path.parent
            )
            tmp_path = Path(tmp_name)
            try:
                stream = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                stream.write(json.dumps(data, indent=2))
                # Flush to disk before the rename publishes it: the provider
                # may already have spent the old refresh token, so a crash
                # leaving an empty auth.json would force ``grok login``.
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(tmp_path, existing_mode)
            os.replace(tmp_path, grok_path)
            # Power loss could otherwise drop the new directory entry and
            # restore the spent refresh token (gptme/gptme#6084).
            fsync_directory(grok_path.parent)
            logger.debug("Updated grok CLI auth file with refreshed tokens")
    except Exception as e:
        logger.debug(f"Failed to update grok CLI auth file: {e}")
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


def _refresh_access_token(
    refresh_token: str, timeout: float | tuple[float, float] = 30
) -> SubscriptionAuth:
    """Refresh access token using OAuth2 refresh_token grant."""
    response = requests.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": OAUTH_CLIENT_ID,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=timeout,
    )

    if response.status_code != 200:
        raise ValueError(
            f"Token refresh failed: {response.status_code} {response.text[:300]}"
        )

    tokens = response.json()
    access_token = tokens.get("access_token")
    new_refresh_token = tokens.get("refresh_token", refresh_token)
    expires_in = tokens.get("expires_in", 21600)  # default 6h

    if not access_token:
        raise ValueError("No access token in refresh response")

    auth = SubscriptionAuth(
        access_token=access_token,
        refresh_token=new_refresh_token,
        expires_at=time.time() + expires_in,
    )
    _save_tokens(auth)
    logger.info("Grok subscription access token refreshed")
    return auth


def oauth_authenticate(
    timeout: float = 300.0,
    on_url_ready: Callable[[str], object] | None = None,
    cancel: threading.Event | None = None,
    defer_save: DeferSave | None = None,
) -> SubscriptionAuth:
    """Authenticate via xAI OAuth PKCE flow and return tokens.

    If valid grok CLI tokens already exist (~/.grok/auth.json), they are
    returned immediately without opening a browser.  Otherwise, the xAI
    PKCE flow opens the user's browser and waits for the OAuth callback on
    localhost:{OAUTH_CALLBACK_PORT}.

    Args:
        timeout: Maximum seconds to wait for the browser callback.
        on_url_ready: Optional callback invoked with the auth URL before the
            browser is opened.  Return ``False`` to skip opening a browser
            while leaving the PKCE flow running.  Raise to abort the flow.
        cancel: Optional event that ends the flow with ``SignInCancelled``.
        defer_save: Optional callback that receives the function storing the
            tokens, instead of the tokens being stored here.
    """
    import base64
    import hashlib
    import http.server
    import secrets
    import time
    import webbrowser
    from urllib.parse import parse_qs, urlencode, urlparse

    cli_auth = _load_grok_cli_tokens()
    if cli_auth is not None and time.time() < cli_auth.expires_at - 300:
        return cli_auth

    code_verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    callback_url = f"http://localhost:{OAUTH_CALLBACK_PORT}/auth/callback"

    auth_params = {
        "client_id": OAUTH_CLIENT_ID,
        "redirect_uri": callback_url,
        "response_type": "code",
        "scope": OAUTH_SCOPES,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    auth_url = f"{OAUTH_AUTH_URL}?{urlencode(auth_params)}"

    should_open_browser = True
    if on_url_ready is not None:
        should_open_browser = on_url_ready(auth_url) is not False
    else:
        from ..util.headless import is_headless

        should_open_browser = not is_headless()

    result: dict = {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            received_state = params.get("state", [None])[0]
            if received_state != state:
                result["error"] = "Invalid state (possible CSRF)"
                self._respond(400, "Security error: invalid state.")
                return
            if "code" in params:
                result["code"] = params["code"][0]
                self._respond(
                    200, "Authentication successful. You can close this window."
                )
            elif "error" in params:
                result["error"] = params.get("error_description", params["error"])[0]
                self._respond(400, f"Error: {result['error']}")

        def _respond(self, status: int, msg: str) -> None:
            body = f"<html><body><p>{msg}</p></body></html>".encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    try:
        server = LoopbackHTTPServer(("127.0.0.1", OAUTH_CALLBACK_PORT), _Handler)
    except OSError as e:
        raise RuntimeError(
            f"Could not start callback server on port {OAUTH_CALLBACK_PORT}: {e}"
        ) from e

    if should_open_browser:
        logger.info("Opening browser for xAI authentication (url: %s)", auth_url)

        def _open() -> None:
            time.sleep(0.5)
            if cancel is not None and cancel.is_set():
                return
            if not webbrowser.open(auth_url):
                logger.warning(
                    "webbrowser.open() returned False for xAI OAuth; URL: %s",
                    auth_url,
                )

        threading.Thread(target=_open, daemon=True).start()
    else:
        if on_url_ready is not None:
            logger.info(
                "Headless host: skipping browser open for xAI authentication (url: %s)",
                auth_url,
            )
        else:
            from ..util.headless import headless_oauth_hint

            print(
                f"\n🔐 Headless host — open this URL to authenticate:\n   {auth_url}",
                flush=True,
            )
            print(f"   {headless_oauth_hint(OAUTH_CALLBACK_PORT)}", flush=True)
            print(
                f"   Waiting for authentication callback on port {OAUTH_CALLBACK_PORT}...",
                flush=True,
            )

    # Monotonic deadline + accepted-socket timeout: HTTPServer.timeout only
    # bounds accept(), not a stalled client on an already-accepted connection.
    deadline = time.monotonic() + timeout
    try:
        while "code" not in result and "error" not in result:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"xAI authentication timed out after {timeout:.0f} seconds."
                )
            raise_if_cancelled(cancel)
            poll = max(0.05, min(30.0, remaining))
            server.timeout = poll if cancel is None else min(poll, CANCEL_POLL_S)
            _Handler.timeout = (
                poll if cancel is None else min(poll, CANCEL_READ_TIMEOUT_S)
            )
            server.handle_request()
    finally:
        server.server_close()

    if "error" in result:
        raise RuntimeError(f"xAI authentication failed: {result['error']}")

    raise_if_cancelled(cancel)
    token_resp = requests.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": OAUTH_CLIENT_ID,
            "grant_type": "authorization_code",
            "code": result["code"],
            "redirect_uri": callback_url,
            "code_verifier": code_verifier,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise RuntimeError(
            f"Token exchange failed: {token_resp.status_code} {token_resp.text[:200]}"
        )
    tokens = token_resp.json()
    access_token = tokens.get("access_token")
    if not access_token:
        raise RuntimeError("No access token in xAI response")
    refresh_token = tokens.get("refresh_token")
    expires_in = tokens.get("expires_in", 21600)

    auth = SubscriptionAuth(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=time.time() + expires_in,
    )
    if defer_save is None:
        _save_tokens(auth)
    else:
        defer_save(lambda: _save_tokens(auth))
    return auth


def get_auth(timeout: float | tuple[float, float] = 30) -> SubscriptionAuth:
    """Get a valid access token, loading or refreshing as needed.

    Priority order:
    1. In-memory cache (if not expired)
    2. grok CLI tokens (~/.grok/auth.json) — if valid or refreshable
    3. gptme-stored tokens (~/.config/gptme/oauth/grok_subscription.json)
    """
    global _auth

    # In-memory cache still valid
    if _auth is not None and time.time() < _auth.expires_at - 300:
        return _auth

    with _auth_lock:
        # Re-check after acquiring lock in case another thread just refreshed
        if _auth is not None and time.time() < _auth.expires_at - 300:
            return _auth

        # Gather candidates: grok CLI tokens take priority (managed by the CLI)
        sources: list[tuple[str, SubscriptionAuth, bool, str | None]] = []
        cli_loaded = _load_grok_cli_tokens_with_key()
        cli_key, cli_auth = cli_loaded if cli_loaded is not None else (None, None)
        if cli_auth is not None:
            sources.append(("grok CLI", cli_auth, True, cli_key))

        stored_auth = _load_stored_tokens()
        if stored_auth is not None:
            sources.append(("gptme storage", stored_auth, False, None))

        last_error: Exception | None = None

        for source_name, source_auth, is_cli, source_key in sources:
            # Still valid?
            if time.time() < source_auth.expires_at - 300:
                _auth = source_auth
                return _auth

            # Try refresh under file lock so concurrent processes reload any
            # tokens already refreshed by another caller before spending the
            # single-use refresh token.
            if source_auth.refresh_token:
                try:
                    if is_cli:
                        grok_path = _get_grok_cli_auth_path()
                        lock_ctx = (
                            _refresh_file_lock(grok_path)
                            if grok_path.exists()
                            else contextlib.nullcontext()
                        )
                        with lock_ctx:
                            if grok_path.exists():
                                reloaded = _load_grok_cli_tokens_with_key()
                                if reloaded is not None:
                                    source_key, source_auth = reloaded
                                    if time.time() < source_auth.expires_at - 300:
                                        _auth = source_auth
                                        return _auth
                            if not source_auth.refresh_token:
                                continue
                            new_auth = _refresh_access_token(
                                source_auth.refresh_token, timeout
                            )
                            _update_grok_cli_tokens(
                                new_auth,
                                source_key=source_key,
                                expected_refresh_token=source_auth.refresh_token,
                                _locked=grok_path.exists(),
                            )
                    else:
                        token_path = _get_token_storage_path()
                        lock_ctx = (
                            _refresh_file_lock(token_path)
                            if token_path.exists()
                            else contextlib.nullcontext()
                        )
                        with lock_ctx:
                            if token_path.exists():
                                reloaded_stored = _load_stored_tokens()
                                if reloaded_stored is not None:
                                    source_auth = reloaded_stored
                                    if time.time() < source_auth.expires_at - 300:
                                        _auth = source_auth
                                        return _auth
                            if not source_auth.refresh_token:
                                continue
                            new_auth = _refresh_access_token(
                                source_auth.refresh_token, timeout
                            )

                    _auth = new_auth
                    # Re-initialize the cached OpenAI client so it uses the new token
                    try:
                        from .llm_openai import _init_openai_client

                        _init_openai_client(
                            "grok-subscription",
                            api_key=_auth.access_token,
                            base_url=GROK_PROXY_URL,
                            default_headers={
                                "x-grok-client-version": GROK_CLIENT_VERSION
                            },
                        )
                    except Exception:
                        pass  # client may not be set up yet; init() will handle it
                    return _auth
                except Exception as e:
                    logger.warning(f"Token refresh failed ({source_name}): {e}")
                    last_error = e

    if last_error is not None:
        raise ValueError(
            f"Grok subscription token refresh failed: {last_error}\n"
            "This may be a temporary issue. If persistent, re-authenticate:\n"
            "  grok login\n"
            "  or: gptme auth grok-subscription"
        ) from last_error

    raise ValueError(
        "Grok subscription not authenticated.\n"
        "Install and authenticate the grok CLI:\n"
        "  grok login\n"
        "Or authenticate directly:\n"
        "  gptme auth grok-subscription"
    )


def init(config: Any) -> bool:
    """Initialize the grok subscription provider.

    Loads stored tokens and registers an OpenAI-compatible client pointed at
    xAI's API using the subscription access token as the bearer credential.
    Returns True whether or not tokens are available (provider is always usable).
    """
    global _auth

    # Collect all token sources
    cli_loaded = _load_grok_cli_tokens_with_key()
    cli_key, cli_auth = cli_loaded if cli_loaded is not None else (None, None)
    stored_auth = _load_stored_tokens()

    initial_auth: SubscriptionAuth | None = None
    for source_auth in [cli_auth, stored_auth]:
        if source_auth is None:
            continue
        if time.time() < source_auth.expires_at - 300:
            initial_auth = source_auth
            break

    if initial_auth is None:
        # Try to refresh from any available refresh token
        for source_name, source_auth, is_cli in [
            ("grok CLI", cli_auth, True),
            ("gptme storage", stored_auth, False),
        ]:
            if source_auth is not None and source_auth.refresh_token:
                try:
                    initial_auth = _refresh_access_token(source_auth.refresh_token)
                    if is_cli:
                        _update_grok_cli_tokens(
                            initial_auth,
                            source_key=cli_key,
                            expected_refresh_token=source_auth.refresh_token,
                        )
                    break
                except Exception as e:
                    logger.debug(
                        f"Token refresh during init failed ({source_name}): {e}"
                    )

    if initial_auth is not None:
        _auth = initial_auth
        from .llm_openai import _init_openai_client

        _init_openai_client(
            "grok-subscription",
            api_key=_auth.access_token,
            base_url=GROK_PROXY_URL,
            default_headers={"x-grok-client-version": GROK_CLIENT_VERSION},
        )
        logger.info("Grok subscription provider initialized with stored tokens")
    else:
        logger.info(
            "Grok subscription provider available "
            "(run 'grok login' or 'gptme auth grok-subscription' to authenticate)"
        )

    return True
