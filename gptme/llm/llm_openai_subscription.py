"""OpenAI Subscription Provider.

Enables use of ChatGPT Plus/Pro subscriptions with gptme through the
ChatGPT backend API (not the Platform API). Uses OAuth 2.0 + PKCE for
authentication.

Uses the OpenAI **Responses API** format (not Chat Completions):
- ``input`` instead of ``messages`` for conversation items
- ``instructions`` for system-level guidance (separated from input)
- SSE events like ``response.output_text.delta`` and ``response.done``
See: https://platform.openai.com/docs/api-reference/responses

Based on opencode-openai-codex-auth plugin OAuth implementation.

NOTICE: For personal development use with your own ChatGPT Plus/Pro subscription.
For production or multi-user applications, use the OpenAI Platform API.

Usage:
    1. First run: `gptme auth openai-subscription` to authenticate
    2. Use model like: openai-subscription/gpt-6-astra

Endpoint: https://chatgpt.com/backend-api/codex/responses

TODO: The regular OpenAI provider (llm_openai.py) could also be migrated to the
Responses API, which would allow unifying both providers. The Responses API is now
the recommended path forward for OpenAI and supports the same models. A unified
provider could share auth, request building, and response parsing, with the only
difference being the auth method (API key vs OAuth) and base URL.
"""

import base64
import hashlib
import http.server
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
import webbrowser
from base64 import urlsafe_b64decode
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlencode, urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

import requests

from ..credentials import get_credentials_dir
from ..message import Message, MessageMetadata
from ..telemetry import record_llm_request
from ..util.file_write import write_private_text
from ..util.loopback_server import LoopbackHTTPServer
from .oauth_signin import (
    CANCEL_POLL_S,
    CANCEL_READ_TIMEOUT_S,
    DeferSave,
    raise_if_cancelled,
)
from .openai_responses import (
    _extract_usage_token_counts,
    _messages_to_responses_input,
    _stream_responses_events,
    _tool_spec_to_responses_tool,
    clamp_responses_instructions,
)
from .request_cancel import RequestAborted, request_aborted
from .responses_phase import ResponsesPhaseCapture
from .responses_reasoning import (
    ReasoningCapture,
    with_reasoning,
    without_reasoning,
)
from .retry_abort import backoff_wait, current_generation
from .retry_policy import (
    is_quota_exhausted,
    outlasts_retries,
    retry_delay_for_error,
)
from .subagent_deadline import remaining_subagent_timeout

logger = logging.getLogger(__name__)

# Module-level session reuses TCP/TLS connections across requests (one per process).
_http_session = requests.Session()

# OAuth Configuration (from opencode)
OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
OAUTH_ISSUER = "https://auth.openai.com"
OAUTH_AUTH_URL = f"{OAUTH_ISSUER}/oauth/authorize"
OAUTH_TOKEN_URL = f"{OAUTH_ISSUER}/oauth/token"
OAUTH_CALLBACK_PORT = 1455
OAUTH_CALLBACK_PATH = "/auth/callback"
OAUTH_REDIRECT_URI = f"http://localhost:{OAUTH_CALLBACK_PORT}{OAUTH_CALLBACK_PATH}"
OAUTH_SCOPES = "openid profile email offline_access"

# Device code login (for headless/SSH hosts), mirroring `codex login --device-auth`
# (openai/codex: codex-rs/login/src/device_code_auth.rs). Not RFC 8628: the
# token endpoint answers 403/404 while pending and, on approval, returns an
# authorization code + PKCE verifier that goes through the normal code exchange.
DEVICE_AUTH_USERCODE_URL = f"{OAUTH_ISSUER}/api/accounts/deviceauth/usercode"
DEVICE_AUTH_TOKEN_URL = f"{OAUTH_ISSUER}/api/accounts/deviceauth/token"
DEVICE_AUTH_VERIFICATION_URL = f"{OAUTH_ISSUER}/codex/device"
DEVICE_AUTH_REDIRECT_URI = f"{OAUTH_ISSUER}/deviceauth/callback"
DEVICE_AUTH_EXPIRES_IN = 15 * 60  # Codex gives up polling after 15 minutes
DEVICE_AUTH_DEFAULT_INTERVAL = 5

# ChatGPT backend API base URL
CHATGPT_BASE_URL = "https://chatgpt.com"
CODEX_ENDPOINT = f"{CHATGPT_BASE_URL}/backend-api/codex/responses"

# Codex Responses API rejects `instructions` above this many characters
# (`invalid_request_error` / `string_above_max_length`). Autocompact sizes
# remaining system/context messages against a *token* budget and can still
# join a few KB over this *character* cap (session 411c: 1,053,460 > 1,048,576).
CODEX_INSTRUCTIONS_MAX_CHARS = 1_048_576


# With a text tool format (markdown, xml) the request carries no API tool list.
# The ChatGPT models are trained to treat that list as the whole truth about their
# tools: with it empty, gpt-5.6-sol answered "the shell tool is unavailable" or made
# up the output in 18 to 22 of 25 first replies, though the prompt described the tool.
# This note, measured on 12 and 12 first replies, brought the tool call up from
# 1 of 25 to 12 of 12 (xml) and was checked on markdown the same way.
TEXT_TOOL_FORMAT_NOTE = (
    "The API's own tool list is empty in this deployment on purpose, because it does "
    "not carry your tools. Your tools are described in this prompt and every one of "
    "them is available. To use a tool, write the call as text in your reply, in the "
    "format shown in this prompt (never as a function call). If a task needs a tool, "
    "call it in your first reply. Never say a tool is unavailable, and never guess "
    "what a tool would have returned."
)


def _text_tool_format_note(tools: list[Any] | None, instructions: str | None) -> str:
    """The note for a request that carries tools only as text, else ``""``.

    The note says the tools are described in the prompt, so it is only sent when
    ``instructions`` holds the tools overview: not for a title or summary request
    built from its own short prompt while the session has tools loaded.
    """
    if tools:
        return ""
    from ..tools import get_tool_format, get_tools  # fmt: skip

    tool_format = get_tool_format()
    if tool_format == "tool" or not get_tools():
        return ""
    overview = "<tools>" if tool_format == "xml" else "# Tools Overview"
    if not instructions or overview not in instructions:
        return ""
    return TEXT_TOOL_FORMAT_NOTE


def _get_token_storage_path() -> Path:
    """Get path to store OAuth tokens."""
    token_dir = get_credentials_dir() / "oauth"
    token_dir.mkdir(parents=True, exist_ok=True)
    return token_dir / "openai_subscription.json"


@dataclass
class SubscriptionAuth:
    """Authentication state for OpenAI subscription."""

    access_token: str
    refresh_token: str | None
    account_id: str
    expires_at: float


# Global auth state
_auth: SubscriptionAuth | None = None
_auth_lock = threading.Lock()


@contextmanager
def _refresh_file_lock() -> Generator[None, None, None]:
    """Serialize token refreshes across processes sharing the token file.

    Best effort: a token in a folder we can't write to (a read-only secret mount)
    must stay usable, so without a lock file the caller goes on unlocked.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return

    token_path = _get_token_storage_path()
    lock_path = token_path.parent / (token_path.name + ".lock")
    fd = None
    locked = False
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
    except OSError as e:
        logger.debug(f"No lock for token refresh ({lock_path}): {e}")
    try:
        yield
    finally:
        if fd is not None:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _generate_pkce() -> tuple[str, str]:
    """Generate PKCE code verifier and challenge."""
    code_verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return code_verifier, code_challenge


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    """Decode JWT payload without verification."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT format")

    payload = parts[1]
    padding = 4 - len(payload) % 4
    if padding != 4:
        payload += "=" * padding

    decoded = urlsafe_b64decode(payload)
    return json.loads(decoded)


def _extract_account_id(access_token: str) -> str:
    """Extract chatgpt-account-id from JWT claims."""
    payload = _decode_jwt_payload(access_token)

    for key, value in payload.items():
        if "openai" in key.lower() and isinstance(value, dict):
            if "organization_id" in value:
                return value["organization_id"]

    if "sub" in payload:
        return payload["sub"]

    raise ValueError("Could not extract account ID from JWT")


def _get_token_expiry(access_token: str) -> float:
    """Extract expiry timestamp from JWT."""
    try:
        payload = _decode_jwt_payload(access_token)
        if "exp" in payload:
            return float(payload["exp"])
    except Exception as e:
        logger.warning(f"Failed to extract token expiry: {e}")
    return time.time() + 3600


def _save_tokens(auth: SubscriptionAuth) -> None:
    """Save tokens to disk."""
    token_path = _get_token_storage_path()
    data = {
        "access_token": auth.access_token,
        "refresh_token": auth.refresh_token,
        "account_id": auth.account_id,
        "expires_at": auth.expires_at,
    }
    write_private_text(token_path, json.dumps(data, indent=2))
    logger.debug(f"Saved tokens to {token_path}")


def _load_tokens() -> SubscriptionAuth | None:
    """Load tokens from disk."""
    token_path = _get_token_storage_path()
    if not token_path.exists():
        return None

    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
        return SubscriptionAuth(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token"),
            account_id=data["account_id"],
            expires_at=data["expires_at"],
        )
    except Exception as e:
        logger.warning(f"Failed to load tokens: {e}")
        return None


def _is_port_available(port: int) -> bool:
    """Check if a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # As http.server.HTTPServer binds: a TIME_WAIT left by a closed callback
        # connection is not a listener and must not block the next sign-in.
        # Not on Windows, where SO_REUSEADDR also lets a bind pass over a live
        # listener, which would make this check always succeed.
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class _OAuthCallbackHandler(http.server.BaseHTTPRequestHandler):
    """HTTP handler for OAuth callback."""

    # Thread-safe state using class variables (single OAuth flow at a time)
    # Protected by port check - only one flow can run on OAUTH_CALLBACK_PORT
    authorization_code: str | None = None
    error: str | None = None
    expected_state: str | None = None  # Set before starting server

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        # Browsers also ask for /favicon.ico and similar; only the callback path counts.
        if parsed.path != OAUTH_CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return

        # Validate the state parameter (CSRF protection). A mismatch is rejected
        # but doesn't end the flow: it's usually a tab left over from an earlier
        # attempt, and the real callback may still arrive.
        received_state = params.get("state", [None])[0]
        if received_state != _OAuthCallbackHandler.expected_state:
            print(
                "   Ignored a sign-in callback from a different attempt "
                "(state mismatch). Use the URL printed most recently.",
                flush=True,
            )
            self._send_error_response(
                "This sign-in link belongs to a different attempt. "
                "Use the URL printed most recently in your terminal."
            )
            return

        if "code" in params:
            _OAuthCallbackHandler.authorization_code = params["code"][0]
            self._send_success_response()
        elif "error" in params:
            err = params.get("error_description", params["error"])[0]
            _OAuthCallbackHandler.error = err
            self._send_error_response(err)
        else:
            self._send_error_response("No authorization code received")

    def _send_success_response(self) -> None:
        html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>gptme - Authentication Successful</title>
</head>
<body style="font-family: system-ui; text-align: center; padding: 50px; color: #222; background: #fafafa;">
<h1 style="font-size: 1.5em;">gptme</h1>
<p style="font-size: 1.2em;">Authentication successful. You can close this window and return to your terminal.</p>
<script>setTimeout(() => window.close(), 3000);</script>
</body>
</html>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode())

    def _send_error_response(self, error: str) -> None:
        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>gptme - Authentication Failed</title>
</head>
<body style="font-family: system-ui; text-align: center; padding: 50px; color: #222; background: #fafafa;">
<h1 style="font-size: 1.5em;">gptme</h1>
<p style="font-size: 1.2em; color: #c00;">Authentication failed: {error}</p>
<p>Please close this window and try again.</p>
</body>
</html>"""
        self.send_response(400)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode())


def _read_pasted_callback(
    read_line: Callable[[], str],
    expected_state: str,
    stop: threading.Event | None = None,
) -> None:
    """Accept the browser's failed ``localhost:1455/auth/callback?...`` URL from the terminal.

    When the browser runs on another machine (phone, laptop over SSH), the
    OAuth redirect to localhost cannot reach this host's callback server. The
    URL in the browser's address bar still carries the code, so let the user
    paste it. Runs in a daemon thread alongside the callback server.

    ``read_line`` should return ``""`` periodically when nothing was typed, so
    the thread notices ``stop`` and exits once the login ends another way.
    """
    while (
        (stop is None or not stop.is_set())
        and _OAuthCallbackHandler.authorization_code is None
        and _OAuthCallbackHandler.error is None
    ):
        try:
            line = read_line().strip()
        except (EOFError, OSError, ValueError):
            print(
                "   No longer reading a pasted URL; still waiting for the browser "
                "(Ctrl+C cancels).",
                flush=True,
            )
            return
        if not line or (stop is not None and stop.is_set()):
            continue
        try:
            params = parse_qs(urlparse(line).query)
        except ValueError:  # e.g. an unmatched "[" in the host
            params = {}
        if not {"state", "code", "error"} & params.keys():
            print(
                "   ✗ That is not a callback URL. Paste the whole address the browser "
                f"ended on: {OAUTH_REDIRECT_URI}?code=...&state=...",
                flush=True,
            )
            continue
        if params.get("state", [None])[0] != expected_state:
            print(
                "   ✗ That URL does not belong to this login attempt (state mismatch). "
                "Paste the callback URL from this login.",
                flush=True,
            )
            continue
        if "code" in params:
            _OAuthCallbackHandler.authorization_code = params["code"][0]
            return
        if "error" in params:
            _OAuthCallbackHandler.error = params.get(
                "error_description", params["error"]
            )[0]
            return
        print("   ✗ No authorization code in that URL.", flush=True)


def oauth_authenticate(
    timeout: float = 300.0,
    on_url_ready: Callable[[str], object] | None = None,
    read_callback_url: Callable[[], str] | None = None,
    cancel: threading.Event | None = None,
    defer_save: DeferSave | None = None,
) -> SubscriptionAuth:
    """Perform OAuth authentication flow.

    Opens browser for user to log in, handles callback, and exchanges
    authorization code for tokens.

    Args:
        timeout: Maximum seconds to wait for the browser callback.  Raises
            ``TimeoutError`` if the user does not complete the flow in time.
        on_url_ready: Optional callback invoked with the auth URL before the
            browser is opened.  Return ``False`` to skip opening a browser
            while leaving the PKCE flow running.  Raise to abort the flow.
        read_callback_url: Optional line reader returning ``""`` when nothing
            was typed within a short poll interval (avoid a bare ``input``: a
            thread stuck in it can hang interpreter exit). When given, the
            user can paste the redirected
            ``http://localhost:1455/auth/callback?...`` URL into the terminal
            if their browser cannot reach this host's callback server.
        cancel: Optional event that ends the flow with ``SignInCancelled``.
        defer_save: Optional callback that receives the function storing the
            tokens, instead of the tokens being stored here.
    """
    if not _is_port_available(OAUTH_CALLBACK_PORT):
        raise ValueError(
            f"Port {OAUTH_CALLBACK_PORT} is not available. "
            "Please close any other gptme instances and try again."
        )

    code_verifier, code_challenge = _generate_pkce()
    state = secrets.token_urlsafe(16)

    auth_params = {
        "client_id": OAUTH_CLIENT_ID,
        "redirect_uri": OAUTH_REDIRECT_URI,
        "response_type": "code",
        "scope": OAUTH_SCOPES,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "originator": "codex_cli_rs",
    }
    auth_url = f"{OAUTH_AUTH_URL}?{urlencode(auth_params)}"

    should_open_browser = True
    if on_url_ready is not None:
        should_open_browser = on_url_ready(auth_url) is not False

    # Reset handler state (protected by port check - only one flow at a time)
    _OAuthCallbackHandler.authorization_code = None
    _OAuthCallbackHandler.error = None
    _OAuthCallbackHandler.expected_state = state  # For CSRF validation

    server = LoopbackHTTPServer(
        ("127.0.0.1", OAUTH_CALLBACK_PORT),
        _OAuthCallbackHandler,
    )

    if should_open_browser:
        print("\n🔐 Opening browser for OpenAI authentication...", flush=True)
        print(f"   If browser doesn't open, visit:\n   {auth_url}", flush=True)

        def open_browser() -> None:
            time.sleep(0.5)
            if cancel is not None and cancel.is_set():
                return
            if not webbrowser.open(auth_url):
                logger.warning(
                    "webbrowser.open() returned False for OpenAI OAuth; URL: %s",
                    auth_url,
                )

        threading.Thread(target=open_browser, daemon=True).start()
    else:
        print(
            f"\n🔐 Headless host — open this URL to authenticate:\n   {auth_url}",
            flush=True,
        )

    print(
        f"   Waiting for authentication callback on port {OAUTH_CALLBACK_PORT}...",
        flush=True,
    )
    paste_stop = threading.Event()
    paste_thread: threading.Thread | None = None
    if read_callback_url is not None:
        print(
            f"   If the browser ends on an unreachable {OAUTH_REDIRECT_URI}?... page,\n"
            "   copy that full URL from its address bar and paste it here:",
            flush=True,
        )
        paste_thread = threading.Thread(
            target=_read_pasted_callback,
            args=(read_callback_url, state, paste_stop),
            daemon=True,
        )
        paste_thread.start()
    # Monotonic deadline: wall-clock jumps must not extend or shrink the wait.
    # HTTPServer.timeout only bounds accept(); handler.timeout bounds reads on
    # an already-accepted socket so a stalled preconnect cannot hang the worker.
    deadline = time.monotonic() + timeout
    try:
        while (
            _OAuthCallbackHandler.authorization_code is None
            and _OAuthCallbackHandler.error is None
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"OpenAI authentication timed out after {timeout:.0f} seconds."
                )
            raise_if_cancelled(cancel)
            poll = max(0.05, min(30.0, remaining))
            # Wake up often enough to notice a pasted callback URL or a cancel.
            server.timeout = poll
            if read_callback_url:
                server.timeout = min(server.timeout, 0.5)
            if cancel is not None:
                server.timeout = min(server.timeout, CANCEL_POLL_S)
            _OAuthCallbackHandler.timeout = (
                poll if cancel is None else min(poll, CANCEL_READ_TIMEOUT_S)
            )
            server.handle_request()
    finally:
        paste_stop.set()
        if paste_thread is not None:
            # Otherwise it can take the answer to setup's next question.
            paste_thread.join(timeout=2)
        _OAuthCallbackHandler.timeout = None
        server.server_close()

    if _OAuthCallbackHandler.error:
        raise ValueError(f"OAuth error: {_OAuthCallbackHandler.error}")

    if not _OAuthCallbackHandler.authorization_code:
        raise ValueError("No authorization code received")

    raise_if_cancelled(cancel)
    print("   Exchanging authorization code for tokens...", flush=True)
    auth = _exchange_code_for_tokens(
        _OAuthCallbackHandler.authorization_code,
        redirect_uri=OAUTH_REDIRECT_URI,
        code_verifier=code_verifier,
        defer_save=defer_save,
    )

    return auth


def _exchange_code_for_tokens(
    code: str,
    *,
    redirect_uri: str,
    code_verifier: str,
    defer_save: DeferSave | None = None,
) -> SubscriptionAuth:
    """Exchange an authorization code for tokens and persist them.

    With ``defer_save`` the tokens are handed to it as a function to call
    instead of being stored here.
    """
    token_response = requests.post(
        OAUTH_TOKEN_URL,
        data={
            "client_id": OAUTH_CLIENT_ID,
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": code_verifier,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )

    if token_response.status_code != 200:
        raise ValueError(
            f"Token exchange failed: {token_response.status_code} - {token_response.text}"
        )

    tokens = token_response.json()
    access_token = tokens.get("access_token")
    refresh_token = tokens.get("refresh_token")

    if not access_token:
        raise ValueError("No access token in response")

    auth = SubscriptionAuth(
        access_token=access_token,
        refresh_token=refresh_token,
        account_id=_extract_account_id(access_token),
        expires_at=_get_token_expiry(access_token),
    )
    if defer_save is None:
        _save_tokens(auth)
    else:
        defer_save(lambda: _save_tokens(auth))
    return auth


class DeviceCodeUnavailable(ValueError):
    """The server gave out no device code, so use another login."""


@dataclass
class DeviceCode:
    """A pending device code login (see ``request_device_code``)."""

    verification_url: str
    user_code: str
    device_auth_id: str
    interval: int


@dataclass
class DeviceCodeGrant:
    """What the device token endpoint returns once the user approves."""

    authorization_code: str
    code_verifier: str


def _parse_device_interval(value: object) -> int:
    # Codex sends the interval as a string ("5"); accept ints too.
    try:
        interval = int(str(value).strip())
    except (TypeError, ValueError):
        return DEVICE_AUTH_DEFAULT_INTERVAL
    return interval if interval > 0 else DEVICE_AUTH_DEFAULT_INTERVAL


def request_device_code(timeout: float = 15) -> DeviceCode:
    """Start a device code login and return the code to show the user."""
    resp = requests.post(
        DEVICE_AUTH_USERCODE_URL,
        json={"client_id": OAUTH_CLIENT_ID},
        timeout=timeout,
    )
    if resp.status_code == 404:
        raise DeviceCodeUnavailable("not enabled for this account")
    if not 200 <= resp.status_code < 300:
        raise DeviceCodeUnavailable(f"status {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as e:
        raise DeviceCodeUnavailable("unexpected response") from e
    user_code = data.get("user_code") or data.get("usercode")
    device_auth_id = data.get("device_auth_id")
    if not user_code or not device_auth_id:
        raise DeviceCodeUnavailable("unexpected response")
    return DeviceCode(
        verification_url=DEVICE_AUTH_VERIFICATION_URL,
        user_code=user_code,
        device_auth_id=device_auth_id,
        interval=_parse_device_interval(data.get("interval")),
    )


def poll_device_code(
    device_code: DeviceCode, timeout: float = 15
) -> DeviceCodeGrant | None:
    """Poll once. Returns ``None`` while the user has not approved yet.

    Network errors propagate unchanged so the caller can retry them.
    """
    resp = requests.post(
        DEVICE_AUTH_TOKEN_URL,
        json={
            "device_auth_id": device_code.device_auth_id,
            "user_code": device_code.user_code,
        },
        timeout=timeout,
    )
    if resp.status_code in (403, 404):
        return None  # authorization pending
    if resp.status_code == 429 or resp.status_code >= 500:
        return None  # server trouble; the code stays valid, so keep polling
    if not 200 <= resp.status_code < 300:
        raise ValueError(f"Device auth failed with status {resp.status_code}")
    data = resp.json()
    try:
        return DeviceCodeGrant(
            authorization_code=data["authorization_code"],
            code_verifier=data["code_verifier"],
        )
    except KeyError as e:
        raise ValueError(f"Unexpected device auth response (missing {e})") from e


def complete_device_code_login(grant: DeviceCodeGrant) -> SubscriptionAuth:
    """Exchange an approved device code grant for tokens and persist them."""
    return _exchange_code_for_tokens(
        grant.authorization_code,
        redirect_uri=DEVICE_AUTH_REDIRECT_URI,
        code_verifier=grant.code_verifier,
    )


def _refresh_access_token(
    refresh_token: str, timeout: float | tuple[float, float] = 30
) -> SubscriptionAuth:
    """Refresh access token using refresh token."""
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
        raise ValueError(f"Token refresh failed: {response.status_code}")

    tokens = response.json()
    access_token = tokens.get("access_token")
    new_refresh_token = tokens.get("refresh_token", refresh_token)

    if not access_token:
        raise ValueError("No access token in refresh response")

    account_id = _extract_account_id(access_token)
    expires_at = _get_token_expiry(access_token)

    auth = SubscriptionAuth(
        access_token=access_token,
        refresh_token=new_refresh_token,
        account_id=account_id,
        expires_at=expires_at,
    )

    _save_tokens(auth)
    logger.info("Access token refreshed successfully")
    return auth


def get_auth(timeout: float | tuple[float, float] = 30) -> SubscriptionAuth:
    """Get current auth, refreshing or prompting login if needed."""
    global _auth
    last_refresh_error: Exception | None = None

    with _auth_lock:
        if _auth is not None and time.time() < _auth.expires_at - 300:
            return _auth

        with _refresh_file_lock():
            # Re-check disk under the file lock in case another process
            # refreshed the token while we were waiting.
            stored_auth = _load_tokens()
            if stored_auth is not None and time.time() < stored_auth.expires_at - 300:
                _auth = stored_auth
                return _auth

            # Prefer the on-disk refresh token when present (it may be newer
            # than a stale in-memory _auth), falling back to in-memory _auth.
            refresh_token = (
                stored_auth.refresh_token
                if stored_auth is not None and stored_auth.refresh_token
                else (_auth.refresh_token if _auth is not None else None)
            )
            if refresh_token:
                try:
                    _auth = _refresh_access_token(refresh_token, timeout=timeout)
                    return _auth
                except Exception as e:
                    logger.warning(f"Token refresh failed: {e}")
                    last_refresh_error = e

    if last_refresh_error is not None:
        # A transport error from the OAuth endpoint is transient, like any other
        # provider connection failure. Re-raise it unchanged so reply() tags it
        # as a provider error, retries it, and lets an interactive session
        # continue; wrapping it in a bare ValueError would end the session.
        # Non-transport failures (invalid refresh token, malformed response)
        # stay non-retryable below.
        if isinstance(last_refresh_error, (requests.ConnectionError, requests.Timeout)):
            last_refresh_error.add_note(
                "OpenAI subscription token refresh failed. "
                "If this persists, re-authenticate with: "
                "gptme auth openai-subscription"
            )
            raise last_refresh_error
        raise ValueError(
            f"OpenAI subscription token refresh failed: {last_refresh_error}\n"
            "This may be a temporary issue (network, OAuth server). "
            "If persistent, re-authenticate with: gptme auth openai-subscription"
        ) from last_refresh_error

    raise ValueError(
        "OpenAI subscription not authenticated.\n"
        "Please run: gptme auth openai-subscription"
    )


def _codex_model_and_effort(
    model: str, reasoning_level: str | None = None
) -> tuple[str, str]:
    """Normalize a gptme model string to Codex backend model + effort.

    ``gpt-5.6-sol`` and ``gpt-5.6-sol:medium`` both become
    ``("gpt-5.6-sol", "medium")``. An explicit suffix (``:high``) wins over
    the default; a context-local or explicit conversation effort wins over both.
    Used by both the request body and the routing ``session_id``
    so equivalent spellings keep cache affinity.
    """
    base_model = model.split(":")[0] if ":" in model else model
    if ":" in model:
        reasoning_level = model.split(":")[1]
    from ..config import get_config

    config = get_config()
    reasoning_level = config.get_env("THINKING_EFFORT") or reasoning_level or "medium"
    return base_model, reasoning_level.strip().lower()


CODEX_INSTRUCTIONS_TRUNCATION_MARKER = (
    "\n\n[... middle of instructions truncated to fit the Codex character cap ...]\n\n"
)


def _clamp_codex_instructions(instructions: str | None) -> str:
    """Keep Codex `instructions` within the Responses API character cap.

    The shared Responses converters already clamp with the same strategy, so
    this is normally a no-op; it remains for instructions passed in directly.
    """
    text = instructions or "You are a helpful assistant."
    return clamp_responses_instructions(
        text, CODEX_INSTRUCTIONS_MAX_CHARS, CODEX_INSTRUCTIONS_TRUNCATION_MARKER
    )


def _transform_to_codex_request(
    input_items: list[dict[str, Any]],
    model: str,
    *,
    instructions: str | None = None,
    stream: bool = True,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a Responses API request body from shared Responses helpers."""
    base_model, reasoning_level = _codex_model_and_effort(model, reasoning_level)

    body: dict[str, Any] = {
        "model": base_model,
        "instructions": _clamp_codex_instructions(instructions),
        "input": input_items,
        "stream": stream,
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {
            "effort": reasoning_level,
        },
    }
    if max_output_tokens is not None:
        body["max_output_tokens"] = max_output_tokens
    return body


class SubscriptionStreamIncompleteError(requests.exceptions.ChunkedEncodingError):
    """HTTP-200 SSE ended without a terminal Responses event or [DONE].

    Event receipt includes metadata and buffered native arguments; it does not
    imply output reached the caller. Neither flag authorizes replaying a request
    after partial output (which may already have triggered tool execution).
    """

    def __init__(self, *, received_events: bool, emitted_output: bool) -> None:
        self.received_events = received_events
        self.emitted_output = emitted_output
        super().__init__("Subscription stream ended before a terminal response event")


def _is_retryable_status(error: requests.HTTPError) -> bool:
    """429 and 5xx from the Codex backend are transient; other statuses are not.

    A 429 ``usage_limit_reached`` is the plan cap: retried only when it
    resets within minutes (gptme/gptme#5907).
    """
    status = getattr(error.response, "status_code", None)
    if status == 429:
        return not is_quota_exhausted(error)
    return status is not None and 500 <= status < 600


def _parse_sse_response(line: bytes | str) -> dict[str, Any] | None:
    """Parse a single SSE line (bytes or str)."""
    if isinstance(line, bytes):
        line = line.decode("utf-8")

    if not line.startswith("data:"):
        return None

    data = line[5:].strip()
    if data == "[DONE]":
        return {"done": True}

    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


def _subagent_time_left() -> float | None:
    """Seconds until a thread-mode subagent's max_time; None outside of one.

    Raises when the subagent was cancelled or its time is up.
    """
    if request_aborted():
        raise RequestAborted("Subagent cancelled during provider request")
    return remaining_subagent_timeout()


def _response_socket(response: requests.Response) -> Any:
    raw = getattr(response, "raw", None)
    sock = getattr(getattr(raw, "connection", None), "sock", None)
    if sock is None:
        # Connection: close responses detach the socket from the connection,
        # but the HTTPResponse's buffered reader still owns it.
        reader = getattr(getattr(getattr(raw, "_fp", None), "fp", None), "raw", None)
        sock = getattr(reader, "_sock", None)
    return sock


def _set_read_timeout(response: requests.Response, timeout: float) -> None:
    """Change how long the next read of an open response may block."""
    if (sock := _response_socket(response)) is not None:
        sock.settimeout(timeout)


@contextmanager
def _response_deadline(response: requests.Response) -> Generator[bool, None, None]:
    """Interrupt even a read buffering an unfinished SSE line or HTTP chunk."""
    left = _subagent_time_left()
    sock = _response_socket(response)
    if left is None or sock is None:
        yield False
        return

    def interrupt() -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # The worker may already have closed the socket.

    raw = response.raw
    pool = getattr(raw, "_pool", None)
    # urllib3 can release a connection at EOF before iter_lines yields. Keep
    # this response out of the shared pool until the watchdog has stopped,
    # so it cannot shut down a socket another request has already borrowed.
    raw._pool = None
    watchdog = threading.Timer(left, interrupt)
    watchdog.daemon = True
    watchdog.start()
    try:
        yield True
    finally:
        watchdog.cancel()
        watchdog.join()
        # Close before restoring the pool, then return its connection slot.
        # Streaming subagent responses are closed rather than drained for reuse.
        response.close()
        raw._pool = pool
        if pool is not None:
            raw.release_conn()


def _drain_completed_response(response: requests.Response) -> bool:
    """Finish a small response tail so urllib3 can reuse the connection."""
    raw = getattr(response, "raw", None)
    if raw is None:
        return False
    connection = getattr(raw, "connection", None)
    sock = getattr(connection, "sock", None)
    if sock is None:
        return False

    # The generation read timeout can be several minutes. Allow only a short
    # idle wait and a small tail after the terminal SSE event has arrived.
    drain_timeout = 0.25
    deadline = time.monotonic() + drain_timeout
    remaining_bytes = 8192
    drained = False
    try:
        previous_timeout = sock.gettimeout()
        sock.settimeout(
            drain_timeout
            if previous_timeout is None
            else min(previous_timeout, drain_timeout)
        )
        # Continue through urllib3's decoder and chunk framing. A direct read
        # from the underlying HTTPResponse can start inside an HTTP chunk.
        with closing(raw.stream(amt=remaining_bytes, decode_content=True)) as tail:
            for chunk in tail:
                remaining_bytes -= len(chunk)
                if remaining_bytes <= 0 or time.monotonic() >= deadline:
                    break
            else:
                drained = True
    except Exception:
        logger.debug("Could not drain completed Codex response", exc_info=True)
    try:
        sock.settimeout(previous_timeout)
    except Exception:
        logger.debug("Could not restore Codex response socket timeout", exc_info=True)
        return False
    return drained


def _conversation_id_for_codex() -> str | None:
    """Resolve the active conversation id for Codex cache routing.

    Server sessions set ``current_conversation_id``. CLI ``chat()`` sets the
    telemetry conversation context from ``logdir.name``. Either is stable
    across turns of one conversation.
    """
    from ..hooks.server_confirm import current_conversation_id
    from ..telemetry import get_conversation_context

    conv_id = current_conversation_id.get()
    if conv_id:
        return conv_id
    conv_id, _ = get_conversation_context()
    return conv_id


def _codex_session_id(model: str) -> str:
    """Conversation-stable ``session_id`` header for the Codex backend.

    A per-request UUID is a pod-routing hint and forces cold-cache pricing
    (OnlyTerp gotcha 9b). Hash conversation id with the *normalized* Codex
    request identity (base model + effort) so a model switch does not reuse
    another model's routing key, while equivalent spellings
    (``gpt-5.6-sol`` vs ``gpt-5.6-sol:medium``) keep affinity. Fall back to
    uuid4 when no conversation context exists (one-shot / isolated tests).
    """
    conv_id = _conversation_id_for_codex()
    if not conv_id:
        return str(uuid4())
    base_model, effort = _codex_model_and_effort(model)
    return str(uuid5(NAMESPACE_URL, f"gptme:codex:{conv_id}:{base_model}:{effort}"))


def stream(
    messages: list[Message],
    model: str,
    tools: list[Any] | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> Generator[str, None, MessageMetadata | None]:
    """Stream completion from ChatGPT subscription API.

    Returns usage metadata dict via generator return value, captured by
    _StreamWithMetadata in the caller.
    """
    auth = get_auth()

    from .models import get_model  # fmt: skip

    base_model, _ = _codex_model_and_effort(model)
    instructions, api_messages = _messages_to_responses_input(
        messages, get_model(f"openai-subscription/{base_model}")
    )

    if note := _text_tool_format_note(tools, instructions):
        instructions = f"{instructions}\n\n{note}" if instructions else note

    reasoning_scope = f"{auth.account_id}:{base_model}"
    request_body = _transform_to_codex_request(
        input_items=with_reasoning(api_messages, reasoning_scope),
        model=model,
        instructions=instructions,
        stream=True,
        max_output_tokens=max_tokens,
    )

    if tools:
        request_body["tools"] = [_tool_spec_to_responses_tool(t) for t in tools]

    headers = {
        "Authorization": f"Bearer {auth.access_token}",
        "Content-Type": "application/json",
        "OpenAI-Beta": "responses=experimental",
        "chatgpt-account-id": auth.account_id,
        "originator": "gptme",
        "session_id": _codex_session_id(model),
    }

    # Timeout is (connect, read). With stream=True the read timeout applies
    # BETWEEN stream chunks — reasoning models (gpt-5.5 high, gpt-5.6-sol)
    # can think for minutes without emitting an event, so the default is
    # deliberately generous. Override via GPTME_SUBSCRIPTION_READ_TIMEOUT
    # for latency-sensitive callers.
    _DEFAULT_READ_TIMEOUT = 600.0
    _env_val = os.environ.get("GPTME_SUBSCRIPTION_READ_TIMEOUT", "")
    if _env_val:
        try:
            _parsed = float(_env_val)
            if _parsed <= 0 or not isfinite(_parsed):
                raise ValueError("must be a positive finite number")
            read_timeout = _parsed
        except ValueError:
            logger.warning(
                "Invalid GPTME_SUBSCRIPTION_READ_TIMEOUT=%r; using default %.0fs",
                _env_val,
                _DEFAULT_READ_TIMEOUT,
            )
            read_timeout = _DEFAULT_READ_TIMEOUT
    else:
        read_timeout = _DEFAULT_READ_TIMEOUT
    # Stream retries, mirroring codex-rs (DEFAULT_STREAM_IDLE_TIMEOUT_MS=300s
    # with DEFAULT_STREAM_MAX_RETRIES=5): silence/drop on the wire is a
    # retryable condition, not fatal. No read timeout is a true upper bound on
    # a reasoning pause, so a timeout alone always has a failure mode; the
    # retry closes it. Only retried BEFORE the first event has been yielded —
    # re-POSTing restarts generation, so retrying after partial output would
    # duplicate content downstream.
    try:
        max_stream_retries = int(
            os.environ.get("GPTME_SUBSCRIPTION_STREAM_RETRIES", "3")
        )
    except ValueError:
        max_stream_retries = 3
    max_stream_retries = max(0, min(max_stream_retries, 100))
    # reply() owns the recovery loop when active; nested adapter retries must
    # not multiply its request allowance. Keep the direct-adapter policy intact.
    from .recovery import (
        notify_retry,
        recovery_active,
        reserve_recovery_request,
        retry_wait_aborted,
    )

    if recovery_active():
        max_stream_retries = 0

    def _open_response() -> requests.Response:
        # A thread-mode subagent must not wait for an answer past its max_time.
        left = _subagent_time_left()
        timeout = (30.0, read_timeout)
        if left is not None:
            timeout = (min(30.0, left), min(read_timeout, left))
        reserve_recovery_request()
        resp = _http_session.post(
            CODEX_ENDPOINT,
            json=request_body,
            headers=headers,
            stream=True,
            timeout=timeout,
            # A 307/308 can resend the POST outside the physical-send budget.
            allow_redirects=not recovery_active(),
        )
        if resp.status_code != 200:
            try:
                with _response_deadline(resp):
                    error_text = resp.text[:500]
            except BaseException:
                # Reading the error body can itself time out or drop; close
                # the response so each retry doesn't leak a socket.
                resp.close()
                raise
            # HTTPError (module `requests`) is a recoverable provider error
            # for interactive recovery. ValueError is not — it looks like a
            # gptme bug and crashes the chat loop. Keep the message format
            # `_classify_fatal_error` already matches for 429/401/503.
            err = requests.HTTPError(
                f"Codex API error {resp.status_code}: {error_text}",
                response=resp,
            )
            resp.close()
            items = request_body["input"]
            if "invalid_encrypted_content" in error_text and any(
                item.get("type") == "reasoning" for item in items
            ):
                # Replaying it is an optimization; don't end the session over it.
                logger.warning("Backend refused earlier reasoning; retrying without it")
                request_body["input"] = without_reasoning(items, reasoning_scope)
                return _open_response()
            raise err
        return resp

    def _hold_deadline(response: requests.Response) -> None:
        # The read timeout starts anew with every read, so shorten it each time.
        if (left := _subagent_time_left()) is not None:
            _set_read_timeout(response, min(read_timeout, left))

    def _sse_events():
        # Captured when the request starts, so an interrupt that lands during
        # a request (before the backoff wait) still aborts the retry.
        generation = current_generation()
        attempts = 0
        yielded_any = False
        reasoning = ReasoningCapture(reasoning_scope)
        response: requests.Response | None = None
        try:
            while True:
                try:
                    response = _open_response()
                    with _response_deadline(response) as watched:
                        _hold_deadline(response)
                        for line in response.iter_lines():
                            data = _parse_sse_response(line) if line else None
                            if data is None:
                                # Blank or a keep-alive comment: also ends a read.
                                _hold_deadline(response)
                                continue
                            if data.get("done"):
                                # Preserve the subscription sentinel contract while
                                # giving the shared parser an explicit terminal event.
                                data = {"type": "response.done"}
                            if data.get("type") in (
                                "response.completed",
                                "response.done",
                                "response.incomplete",
                            ):
                                if not watched and _drain_completed_response(response):
                                    response = None
                                yield data
                                return
                            _hold_deadline(response)
                            yielded_any = True
                            reasoning.feed(data)
                            yield data
                    # The shared parser stops at completed/done/incomplete;
                    # closing this generator there (or on a consumer tool break)
                    # bypasses EOF validation. Only natural, unterminated EOF is
                    # a transport failure. Raise before the parser can reconcile
                    # buffered native JSON into an executable tool call.
                    raise SubscriptionStreamIncompleteError(
                        received_events=yielded_any,
                        emitted_output=any(output),
                    )
                except (
                    requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    requests.HTTPError,
                ) as e:
                    # Close before rebinding so the abandoned SSL socket is
                    # released immediately rather than at interpreter teardown.
                    if response is not None:
                        response.close()
                        response = None
                    if isinstance(e, requests.HTTPError) and not _is_retryable_status(
                        e
                    ):
                        raise
                    if (
                        yielded_any
                        or attempts >= max_stream_retries
                        or outlasts_retries(e, max_stream_retries - attempts)
                    ):
                        raise
                    # Back off (honoring Retry-After) instead of re-sending at
                    # once: the backend is rate-limiting a shared quota.
                    delay = retry_delay_for_error(e, attempts)
                    left = _subagent_time_left()
                    if left is not None and delay >= left:
                        raise
                    attempts += 1
                    logger.warning(
                        "Subscription request failed before first event (%s); "
                        "retrying in %.1fs (%d/%d)",
                        e,
                        delay,
                        attempts,
                        max_stream_retries,
                    )
                    notify_retry(attempts, max_stream_retries + 1, e, delay)
                    if backoff_wait(delay, generation, retry_wait_aborted):
                        raise
        finally:
            # Runs on every exit path: normal return, exception, or GeneratorExit
            # when _stream_responses_events breaks early on response.done.
            # Without this the streaming SSL socket lingers until interpreter
            # teardown and can SIGSEGV when _ssl is finalized out-of-order
            # (status=139, recurring in PM canary with gpt-5.6-sol).
            if response is not None:
                response.close()

    _usage_holder: list[Any] = []

    _served_model: str | None = None

    def _capture_usage(usage: Any) -> None:
        _usage_holder.append(usage)

    def _capture_model(served: str) -> None:
        # Last non-empty wins: response.created/in_progress first, then the
        # response.completed/done value (preferred) when the backend sends it.
        nonlocal _served_model
        _served_model = served

    _incomplete = False

    def _capture_incomplete() -> None:
        nonlocal _incomplete
        _incomplete = True

    _empty_message = False

    def _capture_empty_message() -> None:
        nonlocal _empty_message
        _empty_message = True

    # The parser can raise while the event generator is suspended at yield.
    # Close it explicitly so retained exception tracebacks do not hold sockets.
    phases = ResponsesPhaseCapture()
    output: list[str] = []
    with closing(_sse_events()) as events:
        for chunk in _stream_responses_events(
            phases.events(events),
            usage_callback=_capture_usage,
            model_callback=_capture_model,
            incomplete_callback=_capture_incomplete,
            empty_message_callback=_capture_empty_message,
        ):
            output.append(chunk)
            yield chunk

    # Return usage metadata so _StreamWithMetadata can attach it to the message.
    # _StreamWithMetadata adds the full provider-prefixed model name automatically.
    # Codex always sends an explicit effort (model ``:level`` suffix or the
    # "medium" default); record it even when ``response.done`` omits usage so
    # the session still shows what was requested.
    _, reasoning_effort = _codex_model_and_effort(model)
    effort_meta: MessageMetadata = {"reasoning_effort": reasoning_effort}
    if _served_model is not None:
        # Model id exactly as the ChatGPT backend reported it (e.g.
        # "gpt-5.6-sol"), recorded even when it matches the requested model.
        effort_meta["served_model"] = _served_model
    if _incomplete:
        # `response.incomplete`: an empty reply is a cut-off, not a finish.
        effort_meta["incomplete"] = True
    if _empty_message:
        effort_meta["empty_message"] = True
    effort_meta = phases.metadata(effort_meta, "".join(output)) or effort_meta
    if not _usage_holder:
        return effort_meta
    counts = _extract_usage_token_counts(_usage_holder[0])
    usage_data: dict[str, int] = {}
    if isinstance(counts.input_tokens, int):
        usage_data["input_tokens"] = counts.input_tokens
    if isinstance(counts.output_tokens, int):
        usage_data["output_tokens"] = counts.output_tokens
    if isinstance(counts.cache_read_tokens, int):
        usage_data["cache_read_tokens"] = counts.cache_read_tokens
    if isinstance(counts.cache_creation_tokens, int):
        usage_data["cache_creation_tokens"] = counts.cache_creation_tokens
    if isinstance(counts.reasoning_tokens, int):
        usage_data["reasoning_tokens"] = counts.reasoning_tokens
    if not usage_data:
        return effort_meta
    # The OpenAI and Anthropic clients report every request to telemetry; this
    # route did not, so its tokens were missing from gptme_tokens_processed and
    # gptme_llm_requests. Subscription pricing keeps the recorded cost at 0.
    base_model, _ = _codex_model_and_effort(model)
    record_llm_request(
        provider="openai-subscription",
        model=base_model,
        input_tokens=counts.input_tokens,
        output_tokens=counts.output_tokens,
        cache_creation_tokens=counts.cache_creation_tokens,
        cache_read_tokens=counts.cache_read_tokens,
        total_tokens=counts.total_tokens,
    )
    return cast(MessageMetadata, {**effort_meta, "usage": usage_data})


def chat_with_metadata(
    messages: list[Message],
    model: str,
    tools: list[Any] | None = None,
    **kwargs: Any,
) -> tuple[str, MessageMetadata | None]:
    """Non-streaming completion that also returns the stream's metadata.

    Drains :func:`stream` and keeps its generator return value (usage,
    reasoning effort, served model) instead of discarding it.
    """
    gen = stream(messages, model, tools, **kwargs)
    content_parts: list[str] = []
    while True:
        try:
            content_parts.append(next(gen))
        except StopIteration as e:
            return "".join(content_parts), e.value


def chat(
    messages: list[Message],
    model: str,
    tools: list[Any] | None = None,
    **kwargs: Any,
) -> str:
    """Non-streaming completion from ChatGPT subscription API."""
    content, _ = chat_with_metadata(messages, model, tools, **kwargs)
    return content


def init(config: Any) -> bool:
    """Initialize the OpenAI subscription provider."""
    global _auth

    with _auth_lock, _refresh_file_lock():
        stored_auth = _load_tokens()
        if stored_auth is not None:
            if time.time() < stored_auth.expires_at - 300:
                _auth = stored_auth
                logger.info(
                    "OpenAI subscription provider initialized with stored tokens"
                )
                return True

            if stored_auth.refresh_token:
                try:
                    _auth = _refresh_access_token(stored_auth.refresh_token)
                    logger.info(
                        "OpenAI subscription provider initialized with refreshed token"
                    )
                    return True
                except Exception as e:
                    logger.debug(f"Token refresh failed during init: {e}")

    logger.info(
        "OpenAI subscription provider available "
        "(run 'gptme auth openai-subscription' to authenticate)"
    )
    return True
